"""YAML configuration loading, fixed 8GB profile only (win 6600XT + py3.14.7, linux legacy)."""
import os
from types import SimpleNamespace

import yaml

from .hardware import (
    EXPECTED_LLAMA_COMMIT,
    detect_gpu_vram_mib, discover_cuda_home,
    discover_llama_bin, discover_ort_root, discover_python_bin, normalize_vram_profile,
)

DEFAULT_LLAMA_ARGS = ["-ngl", "99", "-fa", "off", "-c", "8192", "-np", "1", "-t", "8"]
DETECTOR_VRAM_RESERVE_MIB = 1200

PROFILE_SETTINGS = {
    "8+": {
        "vram_budget_mib": 7600,
        "translator_vram_mib": 4300,
        "context_size": 8192,
        "ort_device": "auto",
    },
}
FIXED_PROFILE = "8+"


def _dict(value):
    return value if isinstance(value, dict) else {}


def _section(name, data, defaults):
    merged = dict(defaults)
    merged.update(_dict(data))
    return SimpleNamespace(**merged)


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(base, path):
    if path and not os.path.isabs(path):
        return os.path.abspath(os.path.join(base, path))
    return path


def _positive_int(value, default):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _first_existing(candidates, fallback):
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return fallback


FONT_EXTENSIONS = (".ttf", ".ttc", ".otf")


def _discover_fonts(*directories):
    found = []
    for directory in directories:
        if not directory or not os.path.isdir(directory):
            continue
        try:
            names = sorted(n for n in os.listdir(directory) if n.lower().endswith(FONT_EXTENSIONS))
        except OSError:
            continue
        for name in names:
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                found.append(path)
    return found


def _default_fonts(project, base):
    home = os.path.expanduser("~")
    local = _discover_fonts(
        os.path.join(project, "fonts"),
        os.path.join(base, "fonts"),
        os.path.join(home, ".local", "share", "fonts"),
    )
    system_bold = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]
    system_regular = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    if os.name == "nt":
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
        system_bold.extend([
            os.path.join(windir, "Fonts", "msyhbd.ttc"),
            os.path.join(windir, "Fonts", "msyh.ttc"),
            os.path.join(windir, "Fonts", "simhei.ttf"),
        ])
        system_regular.extend([
            os.path.join(windir, "Fonts", "msyh.ttc"),
            os.path.join(windir, "Fonts", "simhei.ttf"),
        ])
    bold_candidates = [os.environ.get("MANGA_SERVER_FONT_BOLD", "")] + local + system_bold
    regular_candidates = [os.environ.get("MANGA_SERVER_FONT_REGULAR", "")] + local + system_regular
    return _first_existing(bold_candidates, ""), _first_existing(regular_candidates, "")


def _default_llama_args(profile, threads):
    ctx = PROFILE_SETTINGS.get(profile, PROFILE_SETTINGS[FIXED_PROFILE])["context_size"]
    return ["-ngl", "99", "-fa", "off", "-c", str(ctx), "-np", "1", "-t", str(threads)]


def _default_vram_budget(profile, gpu_vram_mib, ort_device):
    settings = PROFILE_SETTINGS.get(profile, PROFILE_SETTINGS[FIXED_PROFILE])
    budget = settings["vram_budget_mib"]
    if not gpu_vram_mib:
        return 6400
    reserve = DETECTOR_VRAM_RESERVE_MIB if ort_device != "cpu" else 0
    capacity = max(settings["translator_vram_mib"], int(gpu_vram_mib) - reserve)
    return min(budget, capacity)


def _defaults(base, project, profile, threads, gpu_vram_mib, ort_device):
    bold, regular = _default_fonts(project, base)
    settings = PROFILE_SETTINGS[profile]
    return {
        "server": {"host": "0.0.0.0", "port": 8080, "max_connections": 64},
        "paths": {
            "models": os.path.join(base, "models"),
            "data": os.path.join(base, "data"),
            "files": os.path.join(base, "data", "files"),
            "font_bold": bold,
            "font_regular": regular,
        },
        "runtime": {
            "cuda_home": discover_cuda_home(project),
            "ort_root": discover_ort_root(project),
            "llama_bin": discover_llama_bin(project),
            "llama_commit": EXPECTED_LLAMA_COMMIT,
            "python_bin": discover_python_bin(project),
            "worker_script": os.path.join(project, "tools", "ml_worker.py"),
            "threads": threads,
            "lama_max_side": 1280,
            "llama_args": _default_llama_args(profile, threads),
            "idle_ttl_seconds": 600,
            "idle_unload_seconds": 300,
            "file_ttl_seconds": 3600,
            "worker_timeout_seconds": 300,
            "vram_budget_mib": _default_vram_budget(profile, gpu_vram_mib, ort_device),
            "start_timeout_seconds": 90,
            "vram_profile": profile,
            "gpu_vram_mib": int(gpu_vram_mib or 0),
            "ort_device": ort_device,
        },
        "models": {
            "detector": "comic-text-detector",
            "ocr": "hayai",
            "ocr_model": "",
            "translator": "murasaki-4b",
            "translator_model": "",
            "translator_vram_mib": settings["translator_vram_mib"],
            "paddleocr": "paddleocr-vl-manga",
            "paddleocr_model": "",
            "paddleocr_mmproj": "",
            "paddleocr_vram_mib": 800,
            "lama": "",
        },
        "limits": {"max_upload_mb": 64, "max_large_bodies": 2, "large_body_threshold_mb": 8},
    }


def _normalize_ort_device(value, default):
    text = str(value or "").strip().lower()
    if not text:
        return default
    if text not in ("auto", "cpu", "cuda", "rocm", "dml"):
        raise ValueError("runtime.ort_device must be auto, cpu, cuda, rocm, or dml")
    return text


def _build(raw, base):
    base = os.path.abspath(base)
    project = _project_root()
    raw_runtime = dict(_dict(raw.get("runtime")))
    raw_profile = raw_runtime.get("vram_profile")
    if raw_profile is None or str(raw_profile).strip() == "":
        profile = FIXED_PROFILE
    else:
        profile = normalize_vram_profile(raw_profile, allow_auto=False)
    gpu_override = _positive_int(raw_runtime.get("gpu_vram_mib"), 0)
    gpu_vram = gpu_override or detect_gpu_vram_mib()
    if not gpu_vram:
        gpu_vram = 8192
    settings = PROFILE_SETTINGS[profile]

    base_threads = max(1, min(os.cpu_count() or 4, 8))
    raw_threads = _positive_int(raw_runtime.get("threads"), 0)
    threads = raw_threads or base_threads

    device_value = os.environ.get("MANGA_SERVER_ORT_DEVICE", "").strip()
    if not device_value:
        device_value = raw_runtime.get("ort_device")
    ort_device = _normalize_ort_device(device_value, settings["ort_device"])

    defaults = _defaults(base, project, profile, threads, gpu_vram, ort_device)

    raw_paths = dict(_dict(raw.get("paths")))
    for key in ("models", "data", "files", "font_bold", "font_regular"):
        if not str(raw_paths.get(key) or "").strip():
            raw_paths.pop(key, None)
    runtime_raw = dict(raw_runtime)
    for key in ("cuda_home", "ort_root", "llama_bin", "python_bin", "worker_script"):
        if not str(runtime_raw.get(key) or "").strip():
            runtime_raw.pop(key, None)
    value = _positive_int(runtime_raw.get("vram_budget_mib"), 0)
    if value:
        runtime_raw["vram_budget_mib"] = value
    else:
        runtime_raw.pop("vram_budget_mib", None)
    if raw_runtime.get("gpu_vram_mib") is not None and not gpu_override:
        runtime_raw.pop("gpu_vram_mib", None)
    runtime_raw["vram_profile"] = profile
    runtime_raw["gpu_vram_mib"] = gpu_vram
    runtime_raw["ort_device"] = ort_device
    if raw_threads:
        runtime_raw["threads"] = threads
    else:
        runtime_raw.pop("threads", None)

    raw_models = dict(_dict(raw.get("models")))
    for key in ("ocr_model", "translator_model", "lama", "paddleocr_model", "paddleocr_mmproj"):
        if not str(raw_models.get(key) or "").strip():
            raw_models.pop(key, None)
    value = _positive_int(raw_models.get("translator_vram_mib"), 0)
    if value:
        raw_models["translator_vram_mib"] = value
    else:
        raw_models.pop("translator_vram_mib", None)

    sections = {}
    for name in ("server", "paths", "runtime", "models", "limits"):
        data = raw.get(name)
        if name == "paths":
            data = raw_paths
        elif name == "runtime":
            data = runtime_raw
        elif name == "models":
            data = raw_models
        sections[name] = _section(name, data, defaults[name])
    cfg = SimpleNamespace(**sections)

    for attr in ("models", "data", "files", "font_bold", "font_regular"):
        setattr(cfg.paths, attr, _resolve(base, getattr(cfg.paths, attr)))
    for attr in ("worker_script", "llama_bin", "python_bin", "cuda_home", "ort_root"):
        value = getattr(cfg.runtime, attr)
        if value:
            setattr(cfg.runtime, attr, _resolve(base, value))
    if isinstance(cfg.runtime.llama_args, str):
        cfg.runtime.llama_args = [part for part in cfg.runtime.llama_args.split() if part]
    else:
        cfg.runtime.llama_args = [str(part) for part in (cfg.runtime.llama_args or [])]
    if not cfg.runtime.llama_args:
        cfg.runtime.llama_args = _default_llama_args(profile, threads)
    cfg.runtime.ort_device = _normalize_ort_device(cfg.runtime.ort_device, settings["ort_device"])
    cfg.runtime.threads = _positive_int(cfg.runtime.threads, base_threads)
    cfg.runtime.vram_budget_mib = _positive_int(cfg.runtime.vram_budget_mib, defaults["runtime"]["vram_budget_mib"])
    cfg.models.translator_vram_mib = _positive_int(
        cfg.models.translator_vram_mib, defaults["models"]["translator_vram_mib"]
    )
    for attr in ("lama_max_side", "idle_ttl_seconds", "start_timeout_seconds"):
        if not getattr(cfg.runtime, attr):
            setattr(cfg.runtime, attr, defaults["runtime"][attr])
    if getattr(cfg.runtime, "idle_unload_seconds", None) is None:
        cfg.runtime.idle_unload_seconds = defaults["runtime"]["idle_unload_seconds"]
    try:
        value = int(cfg.runtime.idle_unload_seconds)
        cfg.runtime.idle_unload_seconds = max(0, value)
    except (TypeError, ValueError):
        cfg.runtime.idle_unload_seconds = defaults["runtime"]["idle_unload_seconds"]
    if getattr(cfg.runtime, "file_ttl_seconds", None) is None:
        cfg.runtime.file_ttl_seconds = defaults["runtime"]["file_ttl_seconds"]
    try:
        value = int(cfg.runtime.file_ttl_seconds)
        cfg.runtime.file_ttl_seconds = max(0, value)
    except (TypeError, ValueError):
        cfg.runtime.file_ttl_seconds = defaults["runtime"]["file_ttl_seconds"]
    try:
        cfg.runtime.worker_timeout_seconds = max(1.0, float(cfg.runtime.worker_timeout_seconds))
    except (TypeError, ValueError):
        cfg.runtime.worker_timeout_seconds = defaults["runtime"]["worker_timeout_seconds"]
    if not cfg.limits.max_upload_mb:
        cfg.limits.max_upload_mb = 64
    cfg.server.max_connections = _positive_int(cfg.server.max_connections, 64)
    cfg.limits.max_large_bodies = _positive_int(cfg.limits.max_large_bodies, 2)
    cfg.limits.large_body_threshold_mb = _positive_int(cfg.limits.large_body_threshold_mb, 8)
    if not cfg.models.ocr_model:
        cfg.models.ocr_model = os.path.join(cfg.paths.models, "hayai-ocr")
    else:
        cfg.models.ocr_model = _resolve(base, cfg.models.ocr_model)
    if not cfg.models.translator_model:
        cfg.models.translator_model = os.path.join(cfg.paths.models, "murasaki-4b", "Murasaki-4B-v0.3.Q4_K_M.gguf")
    else:
        cfg.models.translator_model = _resolve(base, cfg.models.translator_model)
    if not getattr(cfg.models, "paddleocr_model", ""):
        cfg.models.paddleocr_model = os.path.join(cfg.paths.models, "paddleocr-vl-manga", "PaddleOCR-VL-manga-Q4_K_M.gguf")
    else:
        cfg.models.paddleocr_model = _resolve(base, cfg.models.paddleocr_model)
    if not getattr(cfg.models, "paddleocr_mmproj", ""):
        cfg.models.paddleocr_mmproj = os.path.join(cfg.paths.models, "paddleocr-vl-manga", "mmproj-Q8_0.gguf")
    else:
        cfg.models.paddleocr_mmproj = _resolve(base, cfg.models.paddleocr_mmproj)
    if not getattr(cfg.models, "paddleocr_vram_mib", ""):
        cfg.models.paddleocr_vram_mib = 800
    else:
        try:
            cfg.models.paddleocr_vram_mib = int(cfg.models.paddleocr_vram_mib)
        except Exception:
            cfg.models.paddleocr_vram_mib = 800
    if not cfg.models.lama:
        cfg.models.lama = os.path.join(cfg.paths.models, "lama-manga", "lama-manga.safetensors")
    else:
        cfg.models.lama = _resolve(base, cfg.models.lama)
    detector = cfg.models.detector
    if detector and not os.path.isabs(detector):
        if detector.endswith(".onnx"):
            cfg.models.detector = _resolve(cfg.paths.models, detector)
        else:
            cfg.models.detector = os.path.join(cfg.paths.models, detector, detector + ".onnx")
    return cfg


def default_config(base=None):
    base = base or os.getcwd()
    return _build({}, base)


def load_config(path):
    abs_path = os.path.abspath(path)
    with open(abs_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    return _build(raw, os.path.dirname(abs_path))


def load_config_strict(path):
    return load_config(path)
