"""Stateless HTTP application: routing, health, capabilities, file store, model orchestration."""
import hashlib
import logging
import os
import re
import shutil
import threading
from urllib.parse import quote

from .domain import new_id, now_iso, now_mono
from .http_base import (
    FileResponse, RequestError, decode_path, error_response, json_response, mime_for,
    ok_response, parse_json_body, parse_multipart, probe_image,
)
from .llama_manager import ModelInUseError
from .ocr_api import OCRMixin
from .render_api import RenderMixin
from .translate_api import TranslateMixin
from .translator import available_ocr_models, available_profiles, available_translators

log = logging.getLogger("manga-server.api")

UPLOAD_EXTENSIONS = {
    "PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "GIF": ".gif",
    "BMP": ".bmp", "TIFF": ".tiff",
}
MODEL_ORDER = ["murasaki-4b", "paddleocr-vl-manga", "hayai", "detector", "lama"]
WORKER_MODEL_NAMES = {"hayai", "detector", "lama"}
MODEL_ALIASES = {
    "all": "all",
    "murasaki": "murasaki-4b",
    "murasaki-4b": "murasaki-4b",
    "murasaki-4b-v0.3": "murasaki-4b",
    "murasaki-4b-v0.3-q4_k_m": "murasaki-4b",
    "paddleocr-vl-manga": "paddleocr-vl-manga",
    "paddleocr-vl": "paddleocr-vl-manga",
    "paddleocr-vl-for-manga": "paddleocr-vl-manga",
    "paddleocr": "paddleocr-vl-manga",
    "paddle": "paddleocr-vl-manga",
    "hayai": "hayai",
    "hayai-ocr": "hayai",
    "hayai-ocr-v2.7": "hayai",
    "detector": "detector",
    "comic-text-detector": "detector",
    "lama": "lama",
    "lama-manga": "lama",
}


def _is_within(path, root):
    try:
        real = os.path.realpath(path)
        root_real = os.path.realpath(root)
        return os.path.commonpath([real, root_real]) == root_real
    except (OSError, ValueError):
        return False


def _download_disposition(filename):
    raw = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    raw = re.sub(r"[\x00-\x1f\x7f]", "_", raw).strip()
    ext = ""
    if "." in raw:
        candidate = re.sub(r"[^A-Za-z0-9]", "", raw.rsplit(".", 1)[-1])[:16]
        if candidate:
            ext = "." + candidate
    base = raw[: len(raw) - len(ext)] if ext and raw.lower().endswith(ext.lower()) else raw
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    safe = re.sub(r"_+", "_", safe).strip("._-")[:64] or "download"
    ascii_name = safe + ext
    encoded = quote(raw or ascii_name, safe="")
    return "attachment; filename=\"%s\"; filename*=UTF-8''%s" % (ascii_name, encoded)


class App(OCRMixin, TranslateMixin, RenderMixin):
    def __init__(self, cfg, store, worker, models, stop_event=None):
        self.cfg = cfg
        self.store = store
        self.ml = worker
        self.models = models
        self.stop_event = stop_event or threading.Event()
        self.started_ts = now_mono()
        self.started_at = now_iso()
        self._activity_lock = threading.Lock()
        self._activity_cond = threading.Condition(self._activity_lock)
        self._last_activity = now_mono()
        self._inflight = 0
        self._unloading = False
        self._cleaning = False
        self._unload_lock = threading.Lock()
        threading.Thread(target=self._idle_loop, name="idle-model-janitor", daemon=True).start()
        threading.Thread(target=self._file_loop, name="file-ttl-janitor", daemon=True).start()

    def fail(self, status, request_id, code, message):
        return error_response(status, request_id, code, message)

    def ok(self, request_id, result, usage=None, status=200):
        return ok_response(request_id, result, usage, status)

    def public_file(self, rec):
        return {k: v for k, v in rec.items() if k != "path"}

    def resolve_file_path(self, url_or_path):
        if url_or_path.startswith("/v1/files/"):
            fid = url_or_path[len("/v1/files/"):].strip("/")
            rec = self.store.get_file(fid)
            if rec and os.path.isfile(rec["path"]):
                return rec["path"]
            return ""
        if os.path.isfile(url_or_path):
            return url_or_path
        return ""

    def build_generated_file(self, filename, path, width, height):
        if not path or not os.path.isfile(path):
            raise ValueError("generated file missing")
        rec = {
            "file_id": new_id("file"),
            "filename": filename,
            "path": path,
            "size": os.path.getsize(path),
            "sha256": "",
            "created_at": now_iso(),
        }
        if width:
            rec["width"] = int(width)
        if height:
            rec["height"] = int(height)
        return rec

    def save_generated_files(self, records):
        records = [rec for rec in records if rec]
        if records:
            self.store.save_files(records)

    def save_upload(self, data, filename):
        max_bytes = int(self.cfg.limits.max_upload_mb or 64) << 20
        if len(data) > max_bytes:
            raise RequestError(413, "payload_too_large", "file too large")
        name = os.path.basename(filename or "")
        if not name or name in (".", "/"):
            name = "upload.bin"
        fid = new_id("file")
        directory = os.path.join(self.cfg.paths.files, "uploads", fid)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "image.upload")
        try:
            with open(path, "wb") as fh:
                fh.write(data)
            width, height, fmt = probe_image(path)
            ext = UPLOAD_EXTENSIONS.get(str(fmt).upper(), ".img")
            final_path = os.path.join(directory, "image" + ext)
            os.replace(path, final_path)
            path = final_path
        except Exception as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise ValueError(f"invalid image file: {exc}")
        rec = {
            "file_id": fid,
            "filename": name,
            "path": path,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "width": width,
            "height": height,
            "created_at": now_iso(),
        }
        try:
            self.store.save_file(rec)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return rec

    def import_local_file(self, path, filename=""):
        abs_path = os.path.abspath(path)
        if not os.path.isfile(abs_path):
            raise ValueError("image path not accessible")
        try:
            width, height, fmt = probe_image(abs_path)
        except Exception as exc:
            raise ValueError(f"invalid image file: {exc}")
        ext = UPLOAD_EXTENSIONS.get(str(fmt).upper(), ".img")
        fid = new_id("file")
        directory = os.path.join(self.cfg.paths.files, "imports", fid)
        os.makedirs(directory, exist_ok=True)
        dest = os.path.join(directory, "image" + ext)
        digest = hashlib.sha256()
        size = 0
        try:
            with open(abs_path, "rb") as src, open(dest, "wb") as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
                    size += len(chunk)
                    dst.write(chunk)
            rec = {
                "file_id": fid,
                "filename": filename or os.path.basename(abs_path),
                "path": dest,
                "size": size,
                "sha256": digest.hexdigest(),
                "width": width,
                "height": height,
                "created_at": now_iso(),
            }
            self.store.save_file(rec)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return rec

    def _idle_threshold(self):
        try:
            return int(getattr(self.cfg.runtime, "idle_unload_seconds", 300) or 0)
        except Exception:
            return 300

    def _file_ttl(self):
        try:
            return int(getattr(self.cfg.runtime, "file_ttl_seconds", 3600) or 0)
        except Exception:
            return 3600

    def _ml_loaded(self):
        snapshot = getattr(self.ml, "loaded_snapshot", None)
        if callable(snapshot):
            return snapshot()
        return dict(getattr(self.ml, "loaded", None) or {})

    def _any_model_loaded(self):
        loaded = self._ml_loaded()
        if any(loaded.values()):
            return True
        return any(bool(v.get("running")) for v in self.models.status().values())

    def _idle_loop(self):
        while not self.stop_event.wait(15.0):
            try:
                self._maybe_idle_unload()
            except Exception as exc:
                log.warning("idle unload failed: %s", exc)

    def _maybe_idle_unload(self):
        threshold = self._idle_threshold()
        if threshold <= 0:
            return
        with self._activity_lock:
            inflight = self._inflight
            idle = now_mono() - self._last_activity
        if inflight > 0 or idle < threshold:
            return
        if not self._any_model_loaded():
            return
        result = self.unload_models("all", idle_gate=True)
        if result is None:
            return
        log.info("idle unload unloaded=%s busy=%s", result.get("unloaded"), result.get("busy"))

    def _file_loop(self):
        while not self.stop_event.wait(60.0):
            try:
                self._cleanup_expired_files()
            except Exception as exc:
                log.warning("file cleanup failed: %s", exc)

    def _cleanup_expired_files(self):
        ttl = self._file_ttl()
        if ttl <= 0:
            return
        with self._activity_cond:
            if self._inflight > 0:
                return
            self._cleaning = True
        removed = 0
        try:
            expired = self.store.expired_files(ttl)
            root = os.path.abspath(self.cfg.paths.files)
            for rec in expired:
                path = rec.get("path") or ""
                managed = False
                if path:
                    if os.path.islink(path):
                        managed = _is_within(os.path.dirname(path), root)
                    else:
                        managed = _is_within(path, root)
                if managed:
                    try:
                        os.remove(path)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        log.warning("file ttl cleanup failed for %s: %s", rec.get("file_id"), exc)
                        continue
                    self._prune_empty_dirs(os.path.dirname(os.path.abspath(path)), root)
                try:
                    self.store.delete_file(rec["file_id"])
                except Exception:
                    continue
                removed += 1
        finally:
            with self._activity_cond:
                self._cleaning = False
                self._activity_cond.notify_all()
        if removed:
            log.info("file ttl cleanup removed %d expired files", removed)

    def _prune_empty_dirs(self, parent, root):
        current = os.path.realpath(parent) if parent else ""
        root_real = os.path.realpath(root)
        while current and current != root_real and _is_within(current, root_real):
            try:
                if os.path.isdir(current) and not os.listdir(current):
                    os.rmdir(current)
                    current = os.path.dirname(current)
                else:
                    break
            except OSError:
                break

    def unload_models(self, requested, idle_gate=False):
        started = now_mono()
        unloaded = []
        already = []
        busy = []
        errors = {}
        with self._unload_lock:
            if idle_gate:
                threshold = self._idle_threshold()
                with self._activity_cond:
                    idle = now_mono() - self._last_activity
                    if threshold <= 0 or self._inflight > 0 or idle < threshold:
                        return None
                    self._unloading = True
            try:
                targets = list(MODEL_ORDER) if requested == "all" else [requested]
                worker_targets = [t for t in targets if t in WORKER_MODEL_NAMES]
                if worker_targets:
                    try:
                        out = self.ml.unload_models(worker_targets)
                        done = out.get("unloaded") or []
                        skipped = out.get("already_unloaded") or []
                        loaded = self._ml_loaded()
                        for target in worker_targets:
                            if target in done:
                                unloaded.append(target)
                            elif target in skipped:
                                already.append(target)
                            elif loaded.get(target):
                                errors[target] = "unload not confirmed"
                            else:
                                already.append(target)
                    except Exception as exc:
                        for target in worker_targets:
                            errors[target] = str(exc)
                for llama_name in ("murasaki-4b", "paddleocr-vl-manga"):
                    if llama_name in targets:
                        attr = "translator" if llama_name == "murasaki-4b" else "paddleocr"
                        name = getattr(self.cfg.models, attr)
                        try:
                            outcome = self.models.unload(name)
                            if outcome == "unloaded":
                                unloaded.append(llama_name)
                            else:
                                already.append(llama_name)
                        except ModelInUseError as exc:
                            busy.append(llama_name)
                            errors[llama_name] = str(exc)
                        except Exception as exc:
                            errors[llama_name] = str(exc)
            finally:
                if idle_gate:
                    with self._activity_cond:
                        self._unloading = False
                        self._activity_cond.notify_all()
        ordered = lambda values: [m for m in MODEL_ORDER if m in values]
        result = {
            "status": "partial" if busy or errors else "ok",
            "model": requested,
            "unloaded": ordered(unloaded),
            "already_unloaded": ordered(already),
            "busy": ordered(busy),
        }
        if errors:
            result["errors"] = errors
        result["models"] = self.model_status()
        result["idle_unload_seconds"] = self._idle_threshold()
        result["usage"] = {"total_ms": int((now_mono() - started) * 1000)}
        return result

    def handle_model_unload(self, req):
        req_id = new_id("req")
        if req.method.upper() != "POST":
            return self.fail(405, req_id, "method_not_allowed", "POST required")
        requested = "all"
        if req.body and req.body.strip():
            try:
                body = parse_json_body(req.body, 1 << 20)
            except RequestError as exc:
                return self.fail(400, req_id, "bad_request", exc.message)
            if not isinstance(body, dict):
                return self.fail(400, req_id, "bad_request", "invalid request body")
            raw = body.get("model")
            if raw is not None:
                if not isinstance(raw, str):
                    return self.fail(422, req_id, "validation_error", "model must be a string")
                key = raw.strip().lower()
                if key:
                    requested = MODEL_ALIASES.get(key)
                    if requested is None:
                        return self.fail(422, req_id, "validation_error", "unsupported model: " + raw)
        result = self.unload_models(requested)
        usage = result.pop("usage")
        return self.ok(req_id, result, usage)

    def model_status(self):
        out = self.models.status()
        loaded = self._ml_loaded()
        out["hayai"] = {
            "registered": True,
            "backend": "onnx",
            "device": "cpu",
            "residency": "on-demand",
            "vram_mib": 0,
            "running": bool(loaded.get("hayai")),
        }
        out["detector"] = {
            "registered": True,
            "backend": "onnx",
            "device": "auto",
            "residency": "on-demand",
            "vram_mib": 0,
            "running": bool(loaded.get("detector")),
        }
        out["lama"] = {
            "registered": True,
            "backend": "torch",
            "device": "cpu",
            "residency": "on-demand",
            "vram_mib": 0,
            "running": bool(loaded.get("lama")),
        }
        return out

    def handle(self, req):
        path = decode_path(req.path)
        counted = path not in ("/healthz", "/v1/capabilities", "/v1/models/unload")
        if counted:
            with self._activity_cond:
                while (self._unloading or self._cleaning) and not self.stop_event.is_set():
                    self._activity_cond.wait(0.2)
                self._last_activity = now_mono()
                self._inflight += 1
        try:
            return self._route(req)
        except RequestError as exc:
            return self.fail(exc.status, new_id("req"), exc.code, exc.message)
        except Exception as exc:
            log.exception("unhandled request error")
            return self.fail(500, new_id("req"), "internal_error", str(exc))
        finally:
            if counted:
                with self._activity_cond:
                    self._inflight -= 1
                    self._last_activity = now_mono()

    def _route(self, req):
        path = decode_path(req.path)
        if path == "/healthz":
            return self.handle_health(req)
        if path == "/v1/capabilities":
            return self.handle_capabilities(req)
        if path == "/v1/files":
            return self.handle_files(req)
        if path.startswith("/v1/files/"):
            return self.handle_file_get(req, path)
        if path == "/v1/ocr":
            return self.handle_ocr_sync(req)
        if path == "/v1/translate":
            return self.handle_translate_sync(req)
        if path == "/v1/render":
            return self.handle_render_sync(req)
        if path == "/v1/models/unload":
            return self.handle_model_unload(req)
        return self.fail(404, new_id("req"), "not_found", "route not found")

    def handle_health(self, req):
        return json_response(200, {
            "status": "ok",
            "uptime_s": int(now_mono() - self.started_ts),
            "models": self.model_status(),
            "started_at": self.started_at,
        })

    def handle_capabilities(self, req):
        req_id = new_id("req")
        if req.method.upper() != "GET":
            return self.fail(405, req_id, "method_not_allowed", "GET required")
        translators = available_translators(self.cfg)
        ocr_models = available_ocr_models(self.cfg)
        detector_ok = os.path.isfile(self.cfg.models.detector)
        inpaint_ok = os.path.isfile(self.cfg.models.lama)
        result = {
            "ocr_models": ocr_models,
            "translator": ",".join(translators),
            "translators": translators,
            "default_translator": self.cfg.models.translator,
            "detector": "comic-text-detector",
            "detector_ready": detector_ok,
            "inpaint_ready": inpaint_ok,
            "jmanga_ready": False,
            "paddleocr-vl-manga_ready": "paddleocr-vl-manga" in ocr_models,
            "profiles": available_profiles(self.cfg),
            "lang_pairs": [["ja", "zh-Hans"]],
            "input_kinds": ["page", "crop"],
            "render_modes": ["inpaint_only", "inpaint_and_typeset", "typeset_only"],
            "limits": {"max_upload_mb": self.cfg.limits.max_upload_mb},
            "file_ttl_seconds": self._file_ttl(),
            "models": self.model_status(),
        }
        return self.ok(req_id, result)

    def handle_files(self, req):
        req_id = new_id("req")
        if req.method.upper() != "POST":
            return self.fail(405, req_id, "method_not_allowed", "POST required")
        max_bytes = int(self.cfg.limits.max_upload_mb or 64) << 20
        if len(req.body) > max_bytes + (1 << 20):
            return self.fail(413, req_id, "payload_too_large", "payload too large")
        try:
            fields, files = parse_multipart(req.header("Content-Type"), req.body)
        except RequestError as exc:
            return self.fail(400, req_id, "bad_request", exc.message)
        if "file" not in files:
            return self.fail(400, req_id, "bad_request", "missing file field")
        filename, data = files["file"]
        try:
            rec = self.save_upload(data, filename)
        except RequestError as exc:
            return self.fail(exc.status, req_id, exc.code, exc.message)
        except ValueError as exc:
            return self.fail(422, req_id, "validation_error", str(exc))
        return self.ok(req_id, self.public_file(rec), status=201)

    def handle_file_get(self, req, path):
        req_id = new_id("req")
        if req.method.upper() != "GET":
            return self.fail(405, req_id, "method_not_allowed", "GET required")
        fid = path[len("/v1/files/"):].strip("/")
        if not fid or "/" in fid:
            return self.fail(404, req_id, "not_found", "file not found")
        rec = self.store.get_file(fid)
        if rec is None:
            return self.fail(404, req_id, "not_found", "file not found")
        try:
            fh = open(rec["path"], "rb")
        except OSError:
            return self.fail(404, req_id, "not_found", "file content missing")
        try:
            size = os.fstat(fh.fileno()).st_size
        except OSError:
            fh.close()
            return self.fail(404, req_id, "not_found", "file content missing")
        headers = {}
        if req.query_one("download") == "1":
            headers["Content-Disposition"] = _download_disposition(rec["filename"])
        return FileResponse(rec["path"], size, mime_for(rec["path"], rec["filename"]), headers, fh=fh)
