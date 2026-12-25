"""Hardware detection, llama version check, and library-path helpers for manga-server."""
import ctypes
import glob
import json
import os
import platform
import shutil
import subprocess
import sys


PROFILE_HIGH = "8+"
PROFILE_AUTO = "auto"
PROFILE_CHOICES = (PROFILE_HIGH,)
EXPECTED_LLAMA_COMMIT = "cd2112da81ab533ee19315bb1dc94c128f368a44"
EXPECTED_LLAMA_SHORT = EXPECTED_LLAMA_COMMIT[:7]


def normalize_vram_profile(value, allow_auto=True):
    text = str(value or "").strip().lower()
    if text in ("", "auto"):
        if allow_auto:
            return PROFILE_AUTO
        raise ValueError("runtime.vram_profile must be 8+ (auto is not allowed for production)")
    if text in ("4-8", "4-8gb", "low"):
        raise ValueError("runtime.vram_profile 4-8 has been removed; only 8+ is supported")
    if text in ("8+", "8gb+", "8-", "high", "8gb"):
        return PROFILE_HIGH
    raise ValueError("runtime.vram_profile must be 8+ (got %r)" % (value,))


def normalize_vram_profile_explicit(value):
    return normalize_vram_profile(value, allow_auto=False)


def validate_explicit_profile(value):
    return normalize_vram_profile_explicit(value)


def check_llama_version(bin_path, expected_commit=EXPECTED_LLAMA_COMMIT):
    if not bin_path or not os.path.isfile(bin_path):
        return {"ok": False, "output": "", "error": "llama binary not found: %s" % bin_path}
    try:
        proc = subprocess.run(
            [bin_path, "--version"],
            capture_output=True,
            text=True,
            timeout=8.0,
            check=False,
        )
    except Exception as exc:
        return {"ok": False, "output": "", "error": "failed to execute %s: %s" % (bin_path, exc)}
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    short = expected_commit[:7]
    if expected_commit.lower() in out.lower() or short.lower() in out.lower():
        return {"ok": True, "output": out.strip(), "error": ""}
    return {
        "ok": False,
        "output": out.strip()[:2000],
        "error": "llama-server version mismatch: expected commit %s (short %s) not found in output" % (expected_commit, short),
    }


def _expand(path):
    if not path:
        return ""
    return os.path.abspath(os.path.expanduser(str(path)))


def first_dir(candidates):
    for candidate in candidates:
        if candidate and os.path.isdir(os.path.expanduser(candidate)):
            return os.path.abspath(os.path.expanduser(candidate))
    return ""


def _home_glob(*parts):
    pattern = os.path.join(os.path.expanduser("~"), *parts)
    return sorted(glob.glob(pattern), reverse=True)


def _is_cuda_dir(path):
    if not path or not os.path.isdir(path):
        return False
    for rel in ("bin/nvcc", "bin/nvcc.exe", "lib", "lib64", "bin"):
        if os.path.exists(os.path.join(path, rel)):
            return True
    return False


def discover_cuda_home(project):
    env = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or ""
    if env and _is_cuda_dir(env):
        return os.path.abspath(os.path.expanduser(env))
    candidates = [
        os.path.join(project, "vendor", "cuda"),
        os.path.join(project, "vendor", "cuda_home"),
    ]
    candidates.extend(_home_glob("opt", "cuda*"))
    candidates.append(os.path.expanduser("~/.local/cuda"))
    if os.name == "nt":
        bases = [
            os.environ.get("ProgramFiles") or r"C:\Program Files",
            os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)",
        ]
        for base in bases:
            candidates.extend(sorted(glob.glob(
                os.path.join(base, "NVIDIA GPU Computing Toolkit", "CUDA", "v*")
            ), reverse=True))
        candidates.extend(sorted(glob.glob(
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "NVIDIA GPU Computing Toolkit", "CUDA", "v*")
        ), reverse=True))
    else:
        candidates.append("/usr/local/cuda")
        candidates.extend(sorted(glob.glob("/usr/local/cuda-*"), reverse=True))
    for candidate in candidates:
        if _is_cuda_dir(candidate):
            return os.path.abspath(candidate)
    return ""


def discover_ort_root(project):
    candidates = [
        os.environ.get("ORT_ROOT"),
        os.path.join(project, "vendor", "ort"),
        os.path.join(project, "vendor", "ort_root"),
        os.path.join(project, "vendor", "onnxruntime"),
    ]
    candidates.extend(_home_glob("opt", "ort*"))
    for candidate in candidates:
        if not candidate or not os.path.isdir(os.path.expanduser(candidate)):
            continue
        root = os.path.abspath(os.path.expanduser(candidate))
        if any(os.path.isdir(os.path.join(root, sub)) for sub in ("lib", "lib64", "bin")):
            return root
    return ""


def discover_rocm_home(project):
    env = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME") or ""

    def _is_rocm_dir(path):
        if not path or not os.path.isdir(path):
            return False
        for rel in (
            "bin/hipcc", "bin/hipcc.exe", "bin/amdhip64.dll",
            "lib/libamdhip64.so", "lib64/libamdhip64.so",
        ):
            if os.path.exists(os.path.join(path, rel)):
                return True
        return False

    if env and _is_rocm_dir(env):
        return os.path.abspath(os.path.expanduser(env))
    candidates = [
        os.path.join(project, "vendor", "rocm"),
        os.path.join(project, "vendor", "rocm_home"),
    ]
    candidates.extend(_home_glob("opt", "rocm*"))
    if os.name == "nt":
        bases = [
            os.environ.get("ProgramFiles") or r"C:\Program Files",
            os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)",
        ]
        for base in bases:
            candidates.extend(sorted(glob.glob(os.path.join(base, "AMD", "ROCm", "*")), reverse=True))
    else:
        candidates.append("/opt/rocm")
        candidates.extend(sorted(glob.glob("/opt/rocm-*"), reverse=True))
    for candidate in candidates:
        if _is_rocm_dir(candidate):
            return os.path.abspath(candidate)
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return ""


def _cpu_model_name():
    if os.name == "nt":
        return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or ""
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or ""


def _total_ram_mib():
    try:
        if os.name == "nt":
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys // (1024 * 1024))
            return 0
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("MemTotal:") and ":" in line:
                    parts = line.split(":", 1)[1].strip().split()
                    if parts:
                        return int(parts[0]) // 1024
    except Exception:
        pass
    return 0


def detect_cpu():
    logical = int(os.cpu_count() or 1)
    return {
        "machine": platform.machine() or "",
        "model": _cpu_model_name(),
        "logical": logical,
        "recommended_threads": max(1, min(logical, 8)),
        "ram_mib": _total_ram_mib(),
    }


def discover_llama_bin(project):
    env = os.environ.get("LLAMA_SERVER_BIN", "").strip()
    if env:
        return _expand(env)
    names = ("llama-server.exe",) if os.name == "nt" else ("llama-server",)
    candidates = []
    for name in names:
        candidates.extend([
            os.path.join(project, "bin", name),
            os.path.join(project, "vendor", "llama", "bin", name),
            os.path.join(os.path.expanduser("~"), "opt", "llama-dist", "bin", name),
        ])
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    found = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if found:
        return os.path.abspath(found)
    return os.path.join(project, "bin", names[0])


def discover_python_bin(project):
    env = os.environ.get("MANGA_SERVER_PYTHON", "").strip()
    if env:
        expanded = _expand(env)
        if os.path.isfile(expanded):
            return expanded
    is_linux = os.name != "nt"
    candidates = []
    if is_linux:
        candidates = [
            os.path.join(project, ".venv", "bin", "python"),
            os.path.join(project, "venv", "bin", "python"),
            os.path.join(os.path.expanduser("~"), "opt", "venv-ml", "bin", "python"),
            os.path.join(os.path.expanduser("~"), ".venv", "bin", "python"),
            os.path.join(os.path.expanduser("~"), "venv", "bin", "python"),
            os.path.join(project, ".venv", "Scripts", "python.exe"),
            os.path.join(project, "venv", "Scripts", "python.exe"),
        ]
    else:
        candidates = [
            os.path.join(project, ".venv", "Scripts", "python.exe"),
            os.path.join(project, "venv", "Scripts", "python.exe"),
            os.path.join(os.path.expanduser("~"), "opt", "venv-ml", "Scripts", "python.exe"),
            os.path.join(os.path.expanduser("~"), ".venv", "Scripts", "python.exe"),
            os.path.join(os.path.expanduser("~"), "venv", "Scripts", "python.exe"),
            os.path.join(project, ".venv", "bin", "python"),
            os.path.join(project, "venv", "bin", "python"),
        ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    if env:
        return env
    try:
        exe = os.path.abspath(sys.executable or "")
    except Exception:
        exe = sys.executable or ""
    if exe and os.path.isfile(exe):
        return os.path.abspath(exe)
    return ""


def _run_json(command, timeout=4.0):
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except Exception:
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        return json.loads(out.stdout)
    except Exception:
        return None


def _windows_registry_vram_qw():
    if os.name != "nt":
        return []
    try:
        import winreg
    except Exception:
        return []
    results = []
    base = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as cls:
            for i in range(winreg.QueryInfoKey(cls)[0]):
                try:
                    sub = winreg.EnumKey(cls, i)
                except OSError:
                    continue
                if sub.lower() == "properties":
                    continue
                sub_path = base + "\\" + sub
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, sub_path) as key:
                        driver_desc = ""
                        try:
                            driver_desc = str(winreg.QueryValueEx(key, "DriverDesc")[0] or "")
                        except OSError:
                            pass
                        qw = 0
                        try:
                            v, _ = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")
                            qw = int(v)
                        except OSError:
                            try:
                                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, sub_path + r"\HardwareInformation.qwMemorySize") as k2:
                                    v, _ = winreg.QueryValueEx(k2, "")
                                    qw = int(v)
                            except OSError:
                                pass
                        if qw > 0:
                            results.append((driver_desc, qw))
                except OSError:
                    continue
    except OSError:
        pass
    return results


def _windows_gpus():
    exe = shutil.which("powershell") or shutil.which("pwsh")
    reg_entries = _windows_registry_vram_qw()
    reg_map = {}
    for desc, qw in reg_entries:
        try:
            reg_map[desc.lower()] = int(qw)
        except Exception:
            pass
    data = None
    if exe:
        data = _run_json([
            exe, "-NoProfile", "-Command",
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterRAM,DriverVersion,PNPDeviceID | ConvertTo-Json -Compress",
        ], timeout=8.0)
    items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else []) if data else []
    gpus = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or item.get("name") or "GPU")
        vram_bytes = 0
        try:
            raw = item.get("AdapterRAM")
            if raw is None:
                raw = item.get("adapterRAM") or item.get("AdapterRam") or 0
            if raw:
                vram_bytes = max(vram_bytes, int(raw))
        except Exception:
            pass
        lower_name = name.lower()
        for desc_lower, qw in reg_map.items():
            if desc_lower and (desc_lower in lower_name or lower_name in desc_lower or any(tok in lower_name for tok in desc_lower.split() if len(tok) > 3)):
                try:
                    vram_bytes = max(vram_bytes, int(qw))
                except Exception:
                    pass
        if reg_entries and not reg_map:
            try:
                best = max((int(q) for _, q in reg_entries), default=0)
                if best > 0:
                    vram_bytes = max(vram_bytes, best)
            except Exception:
                pass
        mib = 0
        try:
            if vram_bytes > 0:
                mib = int(vram_bytes // (1024 * 1024))
        except Exception:
            mib = 0
        if mib <= 0:
            continue
        if 3800 <= mib <= 4096:
            try:
                import sys as _sys
                print("hardware: detected %s reports %d MiB via AdapterRAM (uint32 truncated); "
                      "checking HardwareInformation.qwMemorySize registry and env override MANGA_SERVER_GPU_VRAM_MIB. "
                      "If this is an 8GB card like RX 6600 XT, set MANGA_SERVER_GPU_VRAM_MIB=8192 or runtime.gpu_vram_mib: 8192." % (name, mib),
                      file=_sys.stderr)
            except Exception:
                pass
        if 3800 <= mib <= 4096 and reg_entries:
            try:
                real = max((int(q) for _, q in reg_entries), default=0) // (1024 * 1024)
                if real >= 7000:
                    mib = real
            except Exception:
                pass
        gpus.append({
            "vendor": "windows",
            "name": name,
            "vram_mib": mib,
            "compute_cap": "",
        })
    if not gpus and reg_entries:
        for desc, qw in reg_entries:
            try:
                mib = int(qw) // (1024 * 1024)
            except Exception:
                continue
            if mib > 0:
                gpus.append({
                    "vendor": "windows",
                    "name": desc or "GPU",
                    "vram_mib": mib,
                    "compute_cap": "",
                })
    if not gpus and exe:
        fallback = _run_json([
            exe, "-NoProfile", "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
        ], timeout=8.0)
        fb_items = fallback if isinstance(fallback, list) else ([fallback] if isinstance(fallback, dict) else []) if fallback else []
        for item in fb_items:
            if not isinstance(item, dict):
                continue
            try:
                mib = int(item.get("AdapterRAM") or 0) // (1024 * 1024)
            except Exception:
                mib = 0
            if mib > 0:
                gpus.append({
                    "vendor": "windows",
                    "name": str(item.get("Name") or "GPU"),
                    "vram_mib": mib,
                    "compute_cap": "",
                })
    return gpus


def detect_gpus():
    env_mib = os.environ.get("MANGA_SERVER_GPU_VRAM_MIB", "").strip()
    gpus = []
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5.0, check=False,
            )
            if out.returncode == 0:
                for line in out.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 2:
                        continue
                    try:
                        mib = int(float(parts[1]))
                    except (TypeError, ValueError):
                        continue
                    gpus.append({
                        "vendor": "nvidia",
                        "name": parts[0],
                        "vram_mib": mib,
                        "compute_cap": parts[2] if len(parts) > 2 else "",
                    })
        except Exception:
            pass
    if not gpus:
        exe = shutil.which("rocm-smi")
        if exe:
            data = _run_json([exe, "--showmeminfo", "vram", "--json"])
            if isinstance(data, dict):
                for key, card in data.items():
                    if not isinstance(card, dict):
                        continue
                    total = None
                    for field, value in card.items():
                        if "vram total memory" in field.lower():
                            try:
                                total = int(value)
                            except (TypeError, ValueError):
                                total = None
                            break
                    if total:
                        gpus.append({
                            "vendor": "amd",
                            "name": str(key),
                            "vram_mib": total // (1024 * 1024),
                            "compute_cap": "",
                        })
    if not gpus and os.name == "nt":
        gpus = _windows_gpus()
    if env_mib:
        try:
            forced = int(env_mib)
        except ValueError:
            forced = 0
        if forced > 0:
            if gpus:
                for gpu in gpus:
                    gpu["vram_mib"] = forced
            else:
                gpus.append({"vendor": "unknown", "name": "configured", "vram_mib": forced, "compute_cap": ""})
    return gpus


def detect_gpu_vram_mib():
    gpus = detect_gpus()
    best = 0
    for gpu in gpus:
        try:
            best = max(best, int(gpu.get("vram_mib") or 0))
        except (TypeError, ValueError):
            continue
    return best


def collect_library_dirs(cuda_home="", ort_root="", extra_dirs=None, rocm_home=""):
    dirs = []
    for item in extra_dirs or ():
        if item and os.path.isdir(item):
            dirs.append(os.path.abspath(item))
    if cuda_home:
        for sub in ("bin", "lib", "lib64"):
            path = os.path.join(cuda_home, sub)
            if os.path.isdir(path):
                dirs.append(os.path.abspath(path))
    for env_name in ("CUDA_PATH", "CUDA_HOME"):
        base = os.environ.get(env_name)
        if base:
            for sub in ("bin", "lib", "lib64"):
                path = os.path.join(base, sub)
                if os.path.isdir(path):
                    dirs.append(os.path.abspath(path))
    if rocm_home:
        for sub in ("bin", "lib", "lib64"):
            path = os.path.join(rocm_home, sub)
            if os.path.isdir(path):
                dirs.append(os.path.abspath(path))
    if ort_root:
        for sub in ("bin", "lib", "lib64"):
            path = os.path.join(ort_root, sub)
            if os.path.isdir(path):
                dirs.append(os.path.abspath(path))
    seen = set()
    out = []
    for path in dirs:
        key = os.path.normcase(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _env_key(env, wanted, default):
    for key in env:
        if key.upper() == wanted:
            return key
    return default


def _merge_prefix(existing, dirs, sep):
    old_parts = [part for part in str(existing or "").split(sep) if part]
    merged = []
    seen = set()
    for path in list(dirs) + old_parts:
        key = os.path.normcase(path)
        if key in seen:
            continue
        seen.add(key)
        merged.append(path)
    return sep.join(merged)


def configure_library_env(env, cuda_home="", ort_root="", extra_dirs=None, bin_dir="", rocm_home=""):
    if not rocm_home:
        rocm_home = env.get("ROCM_PATH") or env.get("ROCM_HOME") or ""
    if not rocm_home:
        rocm_home = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME") or ""
    extra = ([bin_dir] if bin_dir else []) + list(extra_dirs or [])
    dirs = collect_library_dirs(cuda_home, ort_root, extra, rocm_home=rocm_home)
    if os.name == "nt":
        if dirs:
            path_key = _env_key(env, "PATH", "PATH")
            env[path_key] = _merge_prefix(env.get(path_key, ""), dirs, os.pathsep)
            dll_key = _env_key(env, "MANGA_SERVER_DLL_DIRS", "MANGA_SERVER_DLL_DIRS")
            env[dll_key] = _merge_prefix(env.get(dll_key, ""), dirs, os.pathsep)
    else:
        key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        if dirs:
            env[key] = _merge_prefix(env.get(key, ""), dirs, os.pathsep)
    if cuda_home:
        env["CUDA_HOME"] = cuda_home
    if ort_root:
        env["ORT_ROOT"] = ort_root
    if rocm_home:
        env["ROCM_PATH"] = rocm_home
    return env


def register_dll_directories():
    if not hasattr(os, "add_dll_directory"):
        return []
    added = []
    seen = set()
    for path in os.environ.get("MANGA_SERVER_DLL_DIRS", "").split(os.pathsep):
        if not path or path in seen or not os.path.isdir(path):
            continue
        seen.add(path)
        try:
            os.add_dll_directory(path)
            added.append(path)
        except Exception:
            pass
    return added
