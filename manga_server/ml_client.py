"""Client for the persistent Python ML worker using a JSON-line protocol."""
import json
import logging
import os
import queue
import subprocess
import threading
import time

from .hardware import configure_library_env

log = logging.getLogger("manga-server.ml")

LOADED_KEYS = ("detector", "hayai", "lama")


class WorkerBusyError(RuntimeError):
    pass


class MLWorker:
    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._proc = None
        self._closed = False
        self._lines = None
        self._timeout = float(getattr(cfg.runtime, "worker_timeout_seconds", 300) or 300)
        self.loaded = {key: False for key in LOADED_KEYS}

    def loaded_snapshot(self):
        with self._state_lock:
            return dict(self.loaded)

    def _update_loaded_from(self, out):
        with self._state_lock:
            if isinstance(out.get("loaded"), dict):
                for key in LOADED_KEYS:
                    if key in out["loaded"]:
                        self.loaded[key] = bool(out["loaded"][key])

    def _mark_expected_loaded(self, req):
        cmd = req.get("cmd")
        keys = {
            "detect": ("detector",),
            "ocr_page": ("detector", "hayai"),
            "ocr_crop": ("hayai",),
            "render": ("lama",),
        }.get(cmd, ())
        if not keys:
            return
        with self._state_lock:
            if self._closed:
                return
            for key in keys:
                self.loaded[key] = True

    def _build_env(self):
        env = os.environ.copy()
        from .hardware import discover_rocm_home
        import os as _os
        project = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        configure_library_env(
            env,
            cuda_home=self.cfg.runtime.cuda_home,
            ort_root=self.cfg.runtime.ort_root,
            rocm_home=discover_rocm_home(project),
        )
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        return env

    def _start_locked(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._closed:
            raise RuntimeError("ml worker closed")
        if self._proc is not None:
            self._stop_process(self._proc)
            self._proc = None
        args = [
            self.cfg.runtime.python_bin,
            self.cfg.runtime.worker_script,
            "--models-dir", self.cfg.paths.models,
            "--detector", self.cfg.models.detector,
            "--hayai-dir", self.cfg.models.ocr_model,
            "--lama", self.cfg.models.lama,
            "--font", self.cfg.paths.font_bold,
            "--font-regular", self.cfg.paths.font_regular,
            "--threads", str(self.cfg.runtime.threads),
            "--lama-max-side", str(self.cfg.runtime.lama_max_side),
            "--ort-device", self.cfg.runtime.ort_device,
        ]
        env = self._build_env()
        popen_kwargs = dict(
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, bufsize=0,
        )
        if os.name == "nt":
            try:
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            except Exception:
                pass
        proc = subprocess.Popen(args, **popen_kwargs)
        lines = queue.Queue()
        with self._state_lock:
            if self._closed:
                close_proc = proc
                proc = None
            else:
                close_proc = None
                self._proc = proc
                self._lines = lines
        if close_proc is not None:
            self._stop_process(close_proc)
            raise RuntimeError("ml worker closed")
        if proc is None:
            raise RuntimeError("ml worker closed")

        def stdout_reader():
            buf = b""
            try:
                while True:
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        lines.put(line)
                if buf:
                    lines.put(buf)
            except Exception:
                pass
            finally:
                lines.put(None)

        threading.Thread(target=stdout_reader, name="ml-stdout", daemon=True).start()

        def stderr_reader():
            buf = b""
            try:
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        text = line.decode("utf-8", "ignore").strip()
                        if text:
                            log.info("ml-worker: %s", text)
                text = buf.decode("utf-8", "ignore").strip()
                if text:
                    log.info("ml-worker: %s", text)
            except Exception:
                pass

        threading.Thread(target=stderr_reader, name="ml-stderr", daemon=True).start()

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("ml worker closed")
            self._start_locked()

    def _stop_process(self, proc):
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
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
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
        try:
            if os.name == "nt":
                children = []
                try:
                    import psutil  # type: ignore
                    parent = psutil.Process(proc.pid)
                    children = parent.children(recursive=True)
                except Exception:
                    children = []
                for child in children:
                    try:
                        child.terminate()
                    except Exception:
                        pass
                for child in children:
                    try:
                        child.wait(timeout=2.0)
                    except Exception:
                        try:
                            child.kill()
                        except Exception:
                            pass
        except Exception:
            pass

    def _reset_locked(self):
        with self._state_lock:
            proc = self._proc
            self._proc = None
            self._lines = None
            self.loaded = {key: False for key in LOADED_KEYS}
        self._stop_process(proc)

    def _write_all(self, stream, data):
        remaining = memoryview(data)
        while remaining:
            try:
                written = stream.write(remaining)
            except InterruptedError:
                continue
            if not written or written <= 0:
                raise BrokenPipeError("ml worker write failed")
            remaining = remaining[written:]

    def _read_line(self, deadline):
        lines = self._lines
        if lines is None:
            return b""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("ml worker timeout")
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError("ml worker timeout")
            if line is None:
                return b""
            return line

    def call(self, req, timeout=None):
        limit = float(timeout if timeout is not None else self._timeout)
        deadline = time.monotonic() + limit
        if not self._lock.acquire(timeout=max(0.0, limit)):
            raise WorkerBusyError("ml worker busy")
        try:
            if self._closed:
                raise RuntimeError("ml worker closed")
            last_error = None
            for attempt in range(2):
                if self._closed:
                    raise RuntimeError("ml worker closed")
                try:
                    self._start_locked()
                    break
                except Exception as exc:
                    self._reset_locked()
                    last_error = exc
                    if attempt == 1 or self._closed:
                        raise RuntimeError(f"ml worker start: {exc}")
            else:
                raise RuntimeError(f"ml worker start: {last_error}")
            proc = self._proc
            self._mark_expected_loaded(req)
            try:
                line = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
                self._write_all(proc.stdin, line)
                raw = self._read_line(deadline)
                if not raw:
                    raise RuntimeError("eof")
            except TimeoutError as exc:
                self._reset_locked()
                raise RuntimeError(str(exc))
            except Exception:
                self._reset_locked()
                raise RuntimeError("ml worker unavailable")
            try:
                out = json.loads(raw.decode("utf-8", "ignore"))
            except Exception as exc:
                self._reset_locked()
                raise RuntimeError(f"ml worker decode: {exc}")
            if not isinstance(out, dict):
                self._reset_locked()
                raise RuntimeError("ml worker decode: invalid response")
            self._update_loaded_from(out)
            if not out.get("ok"):
                raise RuntimeError(out.get("error") or "ml worker returned failure")
            return out
        finally:
            self._lock.release()

    def close(self):
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            self._proc = None
            self._lines = None
            self.loaded = {key: False for key in LOADED_KEYS}
        self._stop_process(proc)

    def ping(self):
        return self.call({"cmd": "ping"}, timeout=max(30.0, min(10.0, self._timeout) * 3))

    def ping_models(self):
        out = self.ping()
        return out.get("models") or {}

    def detect_page(self, image_path, out_dir, opts=None):
        req = {"cmd": "detect", "image": image_path, "out_dir": out_dir}
        for key in ("conf_thresh", "nms_thresh"):
            if opts and opts.get(key) is not None:
                req[key] = opts[key]
        return self.call(req)

    def ocr_page(self, image_path, out_dir, opts=None):
        req = {"cmd": "ocr_page", "image": image_path, "out_dir": out_dir}
        for key in ("conf_thresh", "nms_thresh"):
            if opts and opts.get(key) is not None:
                req[key] = opts[key]
        return self.call(req)

    def ocr_crop(self, image_path, out_dir, opts=None):
        req = {"cmd": "ocr_crop", "image": image_path, "out_dir": out_dir}
        for key in ("max_patches", "max_new_tokens"):
            if opts and opts.get(key) is not None:
                req[key] = opts[key]
        return self.call(req)

    def render(self, image_path, mask_path, out_dir, mode, blocks, constrain=False):
        return self.call({
            "cmd": "render", "image": image_path, "mask_path": mask_path,
            "out_dir": out_dir, "mode": mode, "blocks": blocks, "constrain": bool(constrain),
        })

    def unload_models(self, models):
        return self.call({"cmd": "unload", "models": list(models)})
