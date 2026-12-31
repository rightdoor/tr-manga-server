"""Managed llama-server subprocesses with refcounts, VRAM budget, LRU eviction, and idle TTL."""
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from .hardware import configure_library_env

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ModelInUseError(RuntimeError):
    pass


class ModelSpec:
    def __init__(self, name, task="", runtime="llama", device="", residency="lru", idle_ttl=600.0,
                 vram_mib=0, model_path="", args=None, start_limit=90.0, port=0, mmproj_path=""):
        self.name = name
        self.task = task
        self.runtime = runtime
        self.device = device
        self.residency = residency
        self.idle_ttl = float(idle_ttl) if idle_ttl else 600.0
        self.vram_mib = int(vram_mib or 0)
        self.model_path = model_path
        self.mmproj_path = mmproj_path or ""
        self.args = list(args or [])
        self.start_limit = float(start_limit) if start_limit else 90.0
        self.port = int(port or 0)


class _StderrBuffer:
    def __init__(self, limit=16384):
        self.limit = limit
        self.buf = bytearray()
        self.lock = threading.Lock()

    def append(self, chunk):
        with self.lock:
            self.buf.extend(chunk)
            if len(self.buf) > self.limit:
                del self.buf[:len(self.buf) - self.limit]

    def text(self):
        with self.lock:
            return bytes(self.buf).decode("utf-8", "ignore")


class Instance:
    def __init__(self, spec, port, proc, stderr):
        self.name = spec.name
        self.url = f"http://127.0.0.1:{port}"
        self.model = spec.model_path
        self.port = port
        self.proc = proc
        self.stderr = stderr
        self.refs = 0
        self.last_used = time.monotonic()
        self.last_used_wall = time.time()
        self.vram = spec.vram_mib

    def alive(self):
        return self.proc is not None and self.proc.poll() is None


def _tail(text, limit=500):
    return text[-limit:]


def _port_free(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


class Manager:
    def __init__(self, bin_path, extra_env=None):
        self.bin = bin_path
        self.extra_env = dict(extra_env or {})
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._specs = {}
        self._instances = {}
        self._starting = {}
        self._vram_budget = 7600
        self._closed = False
        self._stop_event = threading.Event()
        self._janitor = threading.Thread(target=self._janitor_loop, name="llama-janitor", daemon=True)
        self._janitor.start()

    def register(self, spec):
        with self._lock:
            self._specs[spec.name] = spec

    def set_vram_budget(self, mib):
        with self._lock:
            self._vram_budget = int(mib or 7600)

    def _janitor_loop(self):
        while not self._stop_event.wait(30.0):
            self._reap_idle()
        try:
            self._reap_idle()
        except Exception:
            pass

    def _reap_idle(self):
        victims = []
        with self._lock:
            now = time.monotonic()
            for name, inst in list(self._instances.items()):
                spec = self._specs.get(name)
                if not inst.alive():
                    self._instances.pop(name, None)
                    victims.append(inst)
                    continue
                if spec is None or inst.refs > 0:
                    continue
                if now - inst.last_used > spec.idle_ttl:
                    self._instances.pop(name, None)
                    victims.append(inst)
        for victim in victims:
            self._kill_and_wait(victim)

    def _used_vram_locked(self):
        total = sum(self._starting.values())
        for name, inst in self._instances.items():
            spec = self._specs.get(name)
            if spec:
                total += spec.vram_mib
        return total

    def _evict_lru_locked(self, keep, need_mib):
        victims = []
        while self._used_vram_locked() + need_mib > self._vram_budget:
            victim_name = None
            victim = None
            for name, inst in self._instances.items():
                if name == keep or inst.refs > 0:
                    continue
                if victim is None or inst.last_used < victim.last_used:
                    victim = inst
                    victim_name = name
            if victim is None:
                return victims, False
            self._instances.pop(victim_name, None)
            victims.append(victim)
        return victims, True

    def _evict_others_locked(self, keep):
        victims = []
        for name, inst in list(self._instances.items()):
            if name == keep:
                continue
            if inst.refs == 0:
                self._instances.pop(name, None)
                victims.append(inst)
        return victims

    def _healthy(self, base_url):
        req = urllib.request.Request(base_url + "/health", method="GET")
        try:
            with _LOCAL_OPENER.open(req, timeout=0.8) as resp:
                resp.read(4096)
                return resp.status == 200
        except Exception:
            return False

    def _kill_and_wait(self, inst):
        if inst is None:
            return
        proc = inst.proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
        try:
            if os.name == "nt":
                try:
                    import psutil  # type: ignore
                    parent = psutil.Process(proc.pid)
                    for child in parent.children(recursive=True):
                        try:
                            child.terminate()
                        except Exception:
                            pass
                    for child in parent.children(recursive=True):
                        try:
                            child.wait(timeout=2.0)
                        except Exception:
                            try:
                                child.kill()
                            except Exception:
                                pass
                except Exception:
                    pass
        except Exception:
            pass

    def _start(self, spec):
        if not os.path.isfile(self.bin):
            raise RuntimeError(f"llama binary not found: {self.bin}")
        if not os.path.isfile(spec.model_path):
            raise RuntimeError(f"model file not found: {spec.model_path}")
        port = spec.port
        if not port or not _port_free(port):
            port = _free_port()
        args = [self.bin, "-m", spec.model_path, "--host", "127.0.0.1", "--port", str(port)]
        if spec.mmproj_path:
            args += ["--mmproj", spec.mmproj_path]
        args += list(spec.args)
        env = os.environ.copy()
        env.update(self.extra_env)
        lib_path = os.path.dirname(os.path.abspath(self.bin))
        from .hardware import discover_rocm_home
        rocm_home = env.get("ROCM_PATH") or env.get("ROCM_HOME") or discover_rocm_home(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        configure_library_env(
            env,
            cuda_home=env.get("CUDA_HOME", ""),
            ort_root=env.get("ORT_ROOT", ""),
            bin_dir=lib_path,
            rocm_home=rocm_home,
        )
        stderr = _StderrBuffer()
        proc = subprocess.Popen(
            args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, bufsize=0,
        )

        def reader():
            try:
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    stderr.append(chunk)
            except Exception:
                pass

        threading.Thread(target=reader, name="llama-stderr", daemon=True).start()
        inst = Instance(spec, port, proc, stderr)
        deadline = time.time() + spec.start_limit
        while True:
            if self._closed:
                self._kill_and_wait(inst)
                raise RuntimeError("model manager closed")
            if proc.poll() is not None:
                self._kill_and_wait(inst)
                raise RuntimeError(f"model {spec.name} exited: {proc.returncode}: {_tail(stderr.text())}")
            if time.time() >= deadline:
                self._kill_and_wait(inst)
                raise RuntimeError(f"model {spec.name} start timeout: {_tail(stderr.text())}")
            if self._healthy(inst.url):
                return inst
            time.sleep(0.25)

    def acquire(self, name, exclusive=False):
        while True:
            to_kill = []
            action = None
            with self._cond:
                if self._closed:
                    raise RuntimeError("model manager closed")
                spec = self._specs.get(name)
                if spec is None:
                    raise RuntimeError(f"model {name} not registered")
                inst = self._instances.get(name)
                if inst is not None and not inst.alive():
                    self._instances.pop(name, None)
                    to_kill.append(inst)
                    inst = None
                if inst is not None:
                    action = ("check", inst, spec)
                elif name in self._starting:
                    self._cond.wait(timeout=1.0)
                    action = ("wait", None, spec)
                else:
                    victims = []
                    if exclusive:
                        victims.extend(self._evict_others_locked(name))
                    more, fits = self._evict_lru_locked(name, spec.vram_mib)
                    victims.extend(more)
                    to_kill.extend(victims)
                    if fits:
                        self._starting[name] = spec.vram_mib
                        action = ("start", None, spec)
                    else:
                        action = ("nomem", None, spec)
            for victim in to_kill:
                self._kill_and_wait(victim)
            kind, inst, spec = action
            if kind == "wait":
                continue
            if kind == "nomem":
                raise RuntimeError(f"insufficient GPU memory budget for {name}")
            if kind == "check":
                healthy = inst.alive() and self._healthy(inst.url)
                victims = []
                done = False
                result_inst = None
                with self._cond:
                    if self._instances.get(name) is inst:
                        if not healthy or not inst.alive():
                            self._instances.pop(name, None)
                            victims.append(inst)
                        else:
                            inst.refs += 1
                            inst.last_used = time.monotonic()
                            inst.last_used_wall = time.time()
                            if exclusive:
                                victims.extend(self._evict_others_locked(name))
                            result_inst = inst
                            done = True
                for victim in victims:
                    self._kill_and_wait(victim)
                if done:
                    return result_inst
                continue
            if kind == "start":
                inst = None
                try:
                    inst = self._start(spec)
                except Exception:
                    with self._cond:
                        self._starting.pop(name, None)
                        self._cond.notify_all()
                    raise
                abort = False
                with self._cond:
                    if self._closed or name not in self._starting:
                        abort = True
                    else:
                        self._starting.pop(name, None)
                        inst.refs = 1
                        inst.last_used = time.monotonic()
                        inst.last_used_wall = time.time()
                        self._instances[name] = inst
                    self._cond.notify_all()
                if abort:
                    self._kill_and_wait(inst)
                    with self._cond:
                        self._starting.pop(name, None)
                        self._cond.notify_all()
                    raise RuntimeError("model manager closed")
                return inst

    def release(self, inst):
        if inst is None:
            return
        with self._lock:
            current = self._instances.get(inst.name)
            if current is not inst:
                return
            if inst.refs > 0:
                inst.refs -= 1
            inst.last_used = time.monotonic()
            inst.last_used_wall = time.time()

    def unload(self, name):
        while True:
            with self._cond:
                if self._closed:
                    return "already"
                if name in self._starting:
                    self._cond.wait(timeout=1.0)
                    continue
                inst = self._instances.get(name)
                if inst is None:
                    return "already"
                if inst.refs > 0:
                    raise ModelInUseError(f"model {name} is in use")
                self._instances.pop(name, None)
            self._kill_and_wait(inst)
            return "unloaded"

    def stop_all(self):
        victims = []
        with self._cond:
            if not self._closed:
                self._closed = True
                self._stop_event.set()
            victims = list(self._instances.values())
            self._instances.clear()
            self._cond.notify_all()
            while self._starting:
                self._cond.wait(timeout=0.5)
        for inst in victims:
            self._kill_and_wait(inst)

    def get(self, name):
        with self._lock:
            return self._instances.get(name)

    def status(self):
        with self._lock:
            out = {}
            for name, spec in self._specs.items():
                entry = {
                    "registered": True,
                    "vram_mib": spec.vram_mib,
                    "residency": spec.residency,
                    "running": False,
                }
                inst = self._instances.get(name)
                if inst is not None and inst.alive():
                    entry["running"] = True
                    entry["refs"] = inst.refs
                    entry["url"] = inst.url
                    entry["last_used"] = datetime.fromtimestamp(inst.last_used_wall, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
                out[name] = entry
            return out


def _chat_completion_request(url, body, timeout):
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read(8 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "ignore")
        except Exception:
            detail = ""
        raise RuntimeError(f"llama http {exc.code}: {_tail(detail, 400)}")
    except Exception as exc:
        raise RuntimeError(str(exc))
    try:
        out = json.loads(raw.decode("utf-8", "ignore"))
    except Exception as exc:
        raise RuntimeError(f"invalid llama response: {exc}")
    choices = out.get("choices") or []
    if not choices:
        raise RuntimeError("no choices")
    msg = choices[0].get("message") or {}
    usage = out.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
        "latency_ms": int((time.monotonic() - started) * 1000),
    }


def chat_completion(inst, messages, max_tokens=1200, temperature=0.3, timeout=600.0):
    if inst is None:
        raise RuntimeError("no model instance")
    body = json.dumps({
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
        "cache_prompt": True,
    }).encode("utf-8")
    return _chat_completion_request(inst.url, body, timeout)


def mmocr_chat_completion(inst, image_b64, prompt="OCR:", max_tokens=512, temperature=0.0, timeout=60.0):
    if inst is None:
        raise RuntimeError("no model instance")
    payload = {
        "model": inst.name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
                ],
            }
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "repetition_penalty": 1.0,
        "stream": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return _chat_completion_request(inst.url, body, timeout)
