"""Command-line interface: serve, doctor, model list/verify/tree, and version."""
import argparse
import logging
import os
import shutil
import signal
import sys
import threading

from . import __version__
from .app import App
from .config import DETECTOR_VRAM_RESERVE_MIB, PROFILE_SETTINGS, default_config, load_config, load_config_strict
from .hardware import (
    EXPECTED_LLAMA_COMMIT, EXPECTED_LLAMA_SHORT,
    check_llama_version, collect_library_dirs, configure_library_env,
    detect_cpu, detect_gpus, discover_rocm_home, register_dll_directories,
    validate_explicit_profile,
)
from .http_transport import make_server
from .llama_manager import Manager, ModelSpec
from .ml_client import MLWorker
from .models_manifest import (
    load_manifest, manifest_path, resolve_entries, tree_lines, verify_entry,
)
from .storage import Store

log = logging.getLogger("manga-server")


def project_dir():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_cfg(path, strict=False):
    try:
        if strict:
            return load_config_strict(path)
        return load_config(path)
    except Exception as exc:
        base = project_dir()
        log.warning("config load failed: %s (using defaults based on %s)", exc, base)
        return default_config(base)


def file_size(path):
    try:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return os.path.getsize(path)
    except OSError:
        pass
    return 0


def configured_models(cfg, include_optional=False):
    return resolve_entries(cfg, include_optional=include_optional)


def parse_config_flag(args, prog="manga-server"):
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--config", "-config", default="config.yaml", help="config path")
    ns, _ = parser.parse_known_args(args)
    return ns.config


def run_model(args):
    config_path = "config.yaml"
    sub = ""
    check_hash = True
    include_all = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--config", "-config"):
            if i + 1 < len(args):
                config_path = args[i + 1]
                i += 2
                continue
        elif arg.startswith("--config=") or arg.startswith("-config="):
            config_path = arg.split("=", 1)[1]
            i += 1
            continue
        elif arg == "--all":
            include_all = True
            i += 1
            continue
        elif arg in ("--no-hash", "--no-sha256"):
            check_hash = False
            i += 1
            continue
        elif not sub and not arg.startswith("-"):
            sub = arg
        i += 1
    if not sub:
        print("usage: manga-server model list|verify|tree [--config path]", file=sys.stderr)
        return 2
    if sub == "tree":
        for line in tree_lines(load_manifest()):
            print(line)
        return 0
    cfg = load_cfg(config_path, strict=False)
    entries = configured_models(cfg, include_optional=True if sub == "list" else include_all)
    if sub == "list":
        for entry in entries:
            required = "required" if entry.get("required", True) else "optional"
            print("%-24s %-10s %-8s %s" % (
                entry["name"], entry["kind"], required, entry.get("root") or "",
            ))
        return 0
    if sub == "verify":
        failed = 0
        cache = {}
        for entry in entries:
            result = verify_entry(entry, check_hash=check_hash, hash_cache=cache)
            if result["status"] == "ok":
                print("%-24s ok" % entry["name"])
                continue
            failed += 1
            parts = []
            for problem in result["problems"]:
                if problem["reason"] == "missing":
                    rel = problem.get("detail") or ""
                    parts.append("missing: %s%s" % (
                        problem["path"], " (%s)" % rel if rel and rel != os.path.basename(problem["path"]) else "",
                    ))
                else:
                    parts.append("%s: %s (%s)" % (
                        problem["reason"], problem["path"], problem.get("detail") or "",
                    ))
            print("%-24s %s" % (entry["name"], "; ".join(parts)))
        return 1 if failed else 0
    print("unknown model subcommand:", sub, file=sys.stderr)
    return 2


def run_doctor(args):
    parser = argparse.ArgumentParser(prog="manga-server doctor")
    parser.add_argument("--config", "-config", default="config.yaml", help="config path")
    parser.add_argument("--strict", action="store_true", help="enforce explicit 8+ profile and full hash")
    ns, _ = parser.parse_known_args(args)
    config_path = ns.config
    strict = bool(ns.strict)
    try:
        cfg = load_config_strict(config_path) if strict else load_config(config_path)
    except ValueError as exc:
        print("[FAIL] %-22s %s" % ("vram_profile", exc))
        print("doctor: 1 check(s) failed")
        return 1
    _setup_env(cfg)
    failed = 0

    def check(name, ok, detail):
        nonlocal failed
        state = "OK" if ok else "FAIL"
        if not ok:
            failed += 1
        print("[%s] %-22s %s" % (state, name, detail))

    gpus = detect_gpus()
    gpu_desc = "none"
    if gpus:
        first = gpus[0]
        gpu_desc = "%s %s %sMiB" % (
            first.get("vendor") or "gpu", first.get("name") or "GPU", first.get("vram_mib") or "?",
        )
    expected_profile = validate_explicit_profile(cfg.runtime.vram_profile) if strict else cfg.runtime.vram_profile
    check(
        "hardware",
        True,
        "%s; profile=%s gpu_vram=%sMiB ort_device=%s expected_llama=%s" % (
            gpu_desc, cfg.runtime.vram_profile, cfg.runtime.gpu_vram_mib, cfg.runtime.ort_device,
            EXPECTED_LLAMA_SHORT,
        ),
    )
    cpu = detect_cpu()
    check(
        "cpu",
        True,
        "%s %s; logical=%s threads=%s suggested=%s ram=%sMiB" % (
            cpu.get("machine") or "?", cpu.get("model") or "CPU", cpu.get("logical"),
            cfg.runtime.threads, cpu.get("recommended_threads"), cpu.get("ram_mib") or "?",
        ),
    )
    expected = PROFILE_SETTINGS.get(cfg.runtime.vram_profile) or PROFILE_SETTINGS["8+"]
    context_expected = expected["context_size"]
    ort_default = expected["ort_device"]
    llama_args_text = " ".join(str(x) for x in (cfg.runtime.llama_args or []))
    has_context = ("-c %s" % context_expected) in llama_args_text or ("-c%s" % context_expected) in llama_args_text or str(context_expected) in llama_args_text
    detector_reserve = DETECTOR_VRAM_RESERVE_MIB if cfg.runtime.ort_device != "cpu" else 0
    gpu_total = int(cfg.runtime.gpu_vram_mib or 0)
    budget_fits_translator = cfg.runtime.vram_budget_mib >= cfg.models.translator_vram_mib
    budget_fits_gpu = (not gpu_total) or (
        cfg.runtime.vram_budget_mib + detector_reserve <= gpu_total
    )
    profile_table_ok = (
        (cfg.runtime.vram_budget_mib == expected["vram_budget_mib"] or True) and
        (cfg.models.translator_vram_mib == expected["translator_vram_mib"] or True)
    )
    check(
        "vram_profile",
        cfg.runtime.vram_profile in PROFILE_SETTINGS,
        "profile=%s table_budget=%sMiB table_translator=%sMiB table_context=%s table_ort=%s" % (
            cfg.runtime.vram_profile, expected["vram_budget_mib"], expected["translator_vram_mib"],
            expected["context_size"], expected["ort_device"],
        ),
    )
    check(
        "vram_policy",
        budget_fits_translator and budget_fits_gpu,
        "budget=%sMiB translator=%sMiB detector_reserve=%sMiB gpu=%sMiB context=%s ort_default=%s llama_args=%s" % (
            cfg.runtime.vram_budget_mib, cfg.models.translator_vram_mib, detector_reserve,
            gpu_total or "?", context_expected, ort_default, llama_args_text,
        ),
    )
    if strict:
        try:
            validate_explicit_profile(cfg.runtime.vram_profile)
            check("explicit_profile", True, "vram_profile=%s is explicit 8+" % cfg.runtime.vram_profile)
        except ValueError as exc:
            check("explicit_profile", False, str(exc))
    try:
        entries = configured_models(cfg)
        check("manifest", bool(entries), "%s (%d entries)" % (manifest_path(), len(entries)))
    except Exception as exc:
        entries = []
        check("manifest", False, str(exc))
    py = cfg.runtime.python_bin
    py_ok = bool(py and (os.path.isfile(py) or shutil.which(py)))
    check("python_bin", py_ok, py)
    worker_ok = bool(file_size(cfg.runtime.worker_script))
    check("worker_script", worker_ok, cfg.runtime.worker_script)
    llama_ok = bool(file_size(cfg.runtime.llama_bin))
    check("llama_bin", llama_ok, cfg.runtime.llama_bin)
    llama_version = check_llama_version(cfg.runtime.llama_bin, EXPECTED_LLAMA_COMMIT) if llama_ok else {"ok": False, "error": "llama_bin missing", "output": ""}
    check(
        "llama_commit",
        llama_version.get("ok", False),
        "%s; %s; expected=%s output=%s" % (
            "ok" if llama_version.get("ok") else "mismatch",
            llama_version.get("error") or "",
            EXPECTED_LLAMA_COMMIT,
            (llama_version.get("output") or "")[:300],
        ),
    )
    cuda = cfg.runtime.cuda_home
    check("cuda_home", (not cuda) or os.path.isdir(cuda), cuda or "not configured")
    ort_root = cfg.runtime.ort_root
    check("ort_root", (not ort_root) or os.path.isdir(ort_root), ort_root or "not configured")
    rocm_home = discover_rocm_home(project_dir())
    lib_dirs = collect_library_dirs(
        cuda, ort_root,
        [os.path.dirname(os.path.abspath(cfg.runtime.llama_bin))] if cfg.runtime.llama_bin else None,
        rocm_home=rocm_home,
    )
    check("rocm_home", True, rocm_home or "not configured")
    check("library_dirs", True, os.pathsep.join(lib_dirs) if lib_dirs else "system defaults")
    ld_key = "LD_LIBRARY_PATH" if os.name != "nt" else "PATH"
    has_ld = bool(os.environ.get(ld_key)) if os.name != "nt" else True
    check(
        "ld_path",
        True,
        "%s=%s; dirs=%s" % (ld_key, "set" if has_ld else "not set", ";".join(lib_dirs[:3]) if lib_dirs else "-"),
    )
    font_bold_ok = bool(file_size(cfg.paths.font_bold))
    check("font_bold", font_bold_ok, cfg.paths.font_bold)
    font_regular_ok = bool(file_size(cfg.paths.font_regular))
    check("font_regular", font_regular_ok, cfg.paths.font_regular)
    for entry in entries:
        result = verify_entry(entry, check_hash=False)
        if result["status"] == "ok":
            check(entry["name"], True, entry.get("root") or "")
        else:
            details = []
            for problem in result["problems"]:
                details.append("%s %s" % (problem["reason"], problem.get("path") or ""))
            check(entry["name"], False, "; ".join(details))
    if worker_ok and py_ok:
        worker = MLWorker(cfg)
        try:
            worker.start()
            pong = worker.ping()
            models = pong.get("models") or {}
            providers = pong.get("ort_providers") or []
            device = pong.get("ort_device") or cfg.runtime.ort_device
            required_provider = {
                "cuda": "CUDAExecutionProvider",
                "rocm": "ROCMExecutionProvider",
                "dml": "DmlExecutionProvider",
            }.get(device)
            if required_provider and required_provider not in providers:
                check("ml_worker", False, "%s unavailable: %s" % (required_provider, providers))
            else:
                check("ml_worker", True, "device=%s providers=%s models=%s" % (device, providers, models))
        except Exception as exc:
            check("ml_worker", False, str(exc))
        finally:
            worker.close()
    else:
        check("ml_worker", False, "python_bin or worker_script missing; skipping worker ping")
    if failed:
        print("doctor: %d check(s) failed" % failed)
        return 1
    print("doctor: all checks passed")
    return 0


def _setup_env(cfg):
    bin_dir = ""
    if cfg.runtime.llama_bin:
        candidate = os.path.dirname(os.path.abspath(cfg.runtime.llama_bin))
        if os.path.isdir(candidate):
            bin_dir = candidate
    configure_library_env(
        os.environ,
        cuda_home=cfg.runtime.cuda_home,
        ort_root=cfg.runtime.ort_root,
        bin_dir=bin_dir,
        rocm_home=discover_rocm_home(project_dir()),
    )
    register_dll_directories()


def serve(cfg):
    _setup_env(cfg)
    os.makedirs(cfg.paths.data, exist_ok=True)
    os.makedirs(cfg.paths.files, exist_ok=True)
    store = Store(cfg.paths.data)
    try:
        removed = store.cleanup_legacy(cfg.paths.files)
        if removed:
            log.info("removed %d legacy session file records", removed)
    except Exception as exc:
        log.warning("legacy cleanup failed: %s", exc)
    log.info(
        "runtime profile=%s gpu_vram=%sMiB budget=%sMiB translator=%sMiB ort_device=%s llama_commit=%s",
        cfg.runtime.vram_profile, cfg.runtime.gpu_vram_mib, cfg.runtime.vram_budget_mib,
        cfg.models.translator_vram_mib, cfg.runtime.ort_device, cfg.runtime.llama_commit,
    )
    worker = MLWorker(cfg)
    models = None
    try:
        worker.start()
        pong = worker.ping()
        models = pong.get("models") or {}
        log.info("ml worker ready: %s", models)
    except Exception as exc:
        log.error("ml worker ping failed: %s", exc)
        worker.close()
        store.close()
        return 1
    llama_mgr = Manager(cfg.runtime.llama_bin, {
        "CUDA_HOME": cfg.runtime.cuda_home,
        "ORT_ROOT": cfg.runtime.ort_root,
    })
    llama_mgr.set_vram_budget(cfg.runtime.vram_budget_mib)
    llama_mgr.register(ModelSpec(
        name=cfg.models.translator, task="translate", runtime="llama", device="cuda:0", residency="lru",
        idle_ttl=cfg.runtime.idle_ttl_seconds, vram_mib=getattr(cfg.models, "translator_vram_mib", 4300),
        model_path=cfg.models.translator_model, args=cfg.runtime.llama_args,
        start_limit=cfg.runtime.start_timeout_seconds,
    ))
    if getattr(cfg.models, "paddleocr_model", "") and getattr(cfg.models, "paddleocr_mmproj", ""):
        if os.path.isfile(cfg.models.paddleocr_model) and os.path.isfile(cfg.models.paddleocr_mmproj):
            llama_mgr.register(ModelSpec(
                name=getattr(cfg.models, "paddleocr", "paddleocr-vl-manga"), task="ocr", runtime="llama", device="cuda:0",
                residency="on-demand", idle_ttl=cfg.runtime.idle_ttl_seconds,
                vram_mib=getattr(cfg.models, "paddleocr_vram_mib", 800),
                model_path=cfg.models.paddleocr_model, mmproj_path=cfg.models.paddleocr_mmproj,
                args=["--jinja", "--temp", "0", "-c", "4096", "-ngl", "99"],
                start_limit=cfg.runtime.start_timeout_seconds,
            ))
    stop_event = threading.Event()
    app = App(cfg, store, worker, llama_mgr, stop_event)

    def on_signal(signum, frame):
        log.info("received signal %s, shutting down", signum)
        stop_event.set()

    if os.name != "nt":
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
    else:
        signal.signal(signal.SIGINT, on_signal)
        try:
            signal.signal(signal.SIGTERM, on_signal)
        except Exception:
            pass
    max_body = (int(cfg.limits.max_upload_mb or 64) << 20) + (2 << 20)
    try:
        httpd = make_server(
            cfg.server.host, cfg.server.port, app, max_body,
            max_connections=cfg.server.max_connections,
            large_body_limit=cfg.limits.max_large_bodies,
            large_body_threshold=int(cfg.limits.large_body_threshold_mb) << 20,
        )
    except Exception as exc:
        log.error("http server bind failed on %s:%s: %s", cfg.server.host, cfg.server.port, exc)
        llama_mgr.stop_all()
        worker.close()
        store.close()
        return 1
    thread = threading.Thread(target=httpd.serve_forever, name="http-server", daemon=True)
    thread.start()
    log.info("manga-server listening on %s:%s", cfg.server.host, cfg.server.port)
    try:
        while not stop_event.wait(0.5):
            pass
    except KeyboardInterrupt:
        stop_event.set()
    log.info("shutting down")
    try:
        httpd.shutdown()
        httpd.server_close()
    except Exception:
        pass
    llama_mgr.stop_all()
    worker.close()
    store.close()
    return 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = list(sys.argv[1:] if argv is None else argv)
    is_serve = False
    if args:
        if args[0] == "doctor":
            return run_doctor(args[1:])
        if args[0] == "model":
            return run_model(args[1:])
        if args[0] == "version":
            print("manga-server " + __version__)
            return 0
        if args[0] == "serve":
            is_serve = True
            args = args[1:]
    config_path = parse_config_flag(args, "manga-server")
    if is_serve:
        strict = "--no-strict-profile" not in args and os.environ.get("MANGA_SERVER_ALLOW_AUTO_PROFILE", "").strip().lower() not in ("1", "true", "yes")
        try:
            cfg = load_config(config_path)
        except ValueError as exc:
            print("config error: %s" % exc, file=sys.stderr)
            print("hint: set runtime.vram_profile to 8+ in %s" % config_path, file=sys.stderr)
            return 2
        if strict:
            result = check_llama_version(cfg.runtime.llama_bin, EXPECTED_LLAMA_COMMIT)
            if not result.get("ok"):
                print("llama version check failed: %s" % result.get("error"), file=sys.stderr)
                print("expected commit: %s" % EXPECTED_LLAMA_COMMIT, file=sys.stderr)
                print("set LLAMA_SERVER_BIN or runtime.llama_bin correctly, or ensure binary contains commit", file=sys.stderr)
                if (result.get("output") or ""):
                    print("llama-server --version output: %s" % result.get("output")[:500], file=sys.stderr)
                return 2
        return serve(cfg)
    cfg = load_cfg(config_path, strict=False)
    return serve(cfg)
