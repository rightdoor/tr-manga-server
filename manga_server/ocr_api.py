"""Stateless OCR handlers: sync OCR over hayai ONNX or paddleocr-vl-manga VLM."""
import base64
import io
import os
import shutil
import time

from .domain import PADDLE_OCR, apply_reading_order, bbox_obj, new_id
from .http_base import (
    RequestError, extract_ocr_options, parse_float_or_none, parse_json_body, parse_multipart,
)
from .ml_client import WorkerBusyError


def normalize_ocr_model(model):
    if model is not None and not isinstance(model, str):
        raise ValueError(f"unsupported OCR model: {model}")
    value = (model or "").strip().lower()
    if value in ("", "auto", "hayai", "hayai-ocr", "hayai-ocr-v2.7"):
        return "hayai"
    if value in ("paddle", "paddleocr", "paddleocr-vl", "paddleocr-vl-manga", "paddleocr-vl-for-manga"):
        return PADDLE_OCR
    raise ValueError(f"unsupported OCR model: {model}")


def normalize_bbox(raw):
    if not isinstance(raw, dict):
        return bbox_obj()
    try:
        return bbox_obj(
            raw.get("x", 0.0), raw.get("y", 0.0), raw.get("w", 0.0), raw.get("h", 0.0), raw.get("angle", 0.0) or 0.0
        )
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid bbox")


class OCRMixin:
    def handle_ocr_sync(self, req):
        req_id = new_id("req")
        if req.method.upper() != "POST":
            return self.fail(405, req_id, "method_not_allowed", "POST required")
        content_type = req.header("Content-Type")
        file_id = ""
        input_kind = ""
        profile = ""
        model_name = ""
        opts = {}
        if content_type.lower().startswith("multipart/"):
            max_bytes = int(self.cfg.limits.max_upload_mb or 64) << 20
            if len(req.body) > max_bytes + (1 << 20):
                return self.fail(413, req_id, "payload_too_large", "payload too large")
            try:
                fields, files = parse_multipart(content_type, req.body)
            except RequestError as exc:
                return self.fail(400, req_id, "bad_request", "invalid multipart form: " + exc.message)
            if "file" not in files:
                return self.fail(400, req_id, "bad_request", "missing file field")
            filename, data = files["file"]
            try:
                rec = self.save_upload(data, filename)
            except RequestError as exc:
                return self.fail(422, req_id, "validation_error", exc.message)
            except ValueError as exc:
                return self.fail(422, req_id, "validation_error", str(exc))
            file_id = rec["file_id"]
            input_kind = fields.get("input_kind", "")
            profile = fields.get("profile", "")
            model_name = fields.get("model", "")
            try:
                opts = extract_ocr_options({
                    "conf_thresh": parse_float_or_none(fields.get("conf_thresh")),
                    "nms_thresh": parse_float_or_none(fields.get("nms_thresh")),
                })
            except ValueError as exc:
                return self.fail(422, req_id, "validation_error", str(exc))
        else:
            try:
                body = parse_json_body(req.body, 2 << 20)
            except RequestError as exc:
                return self.fail(400, req_id, "bad_request", exc.message)
            if not isinstance(body, dict):
                return self.fail(400, req_id, "bad_request", "invalid request body")
            file_id = body.get("file_id") or ""
            input_kind = body.get("input_kind") or ""
            profile = body.get("profile") or ""
            model_name = body.get("model") or ""
            if file_id and not isinstance(file_id, str):
                return self.fail(422, req_id, "validation_error", "file_id must be a string")
            if model_name and not isinstance(model_name, str):
                return self.fail(422, req_id, "validation_error", "unsupported OCR model: " + str(model_name))
            try:
                opts = extract_ocr_options(body.get("options"))
            except ValueError as exc:
                return self.fail(422, req_id, "validation_error", str(exc))
            if not file_id:
                raw_image = body.get("image")
                raw_path = body.get("image_path")
                if raw_image is not None and not isinstance(raw_image, str):
                    return self.fail(422, req_id, "validation_error", "image must be a string")
                if raw_path is not None and not isinstance(raw_path, str):
                    return self.fail(422, req_id, "validation_error", "image_path must be a string")
                path = raw_image or raw_path or ""
                if not path:
                    return self.fail(422, req_id, "validation_error", "file_id or image is required")
                try:
                    rec = self.import_local_file(path, "")
                except ValueError as exc:
                    return self.fail(422, req_id, "validation_error", str(exc))
                file_id = rec["file_id"]
        try:
            ocr_norm = normalize_ocr_model(model_name)
        except ValueError as exc:
            return self.fail(422, req_id, "validation_error", str(exc))
        if ocr_norm == PADDLE_OCR and not self.paddleocr_available():
            return self.fail(422, req_id, "validation_error", "ocr model unavailable: " + PADDLE_OCR)
        input_kind = input_kind or "page"
        if not isinstance(input_kind, str) or input_kind not in ("page", "crop"):
            return self.fail(422, req_id, "validation_error", "input_kind must be page or crop")
        if profile is not None and not isinstance(profile, str):
            return self.fail(422, req_id, "validation_error", "profile must be a string")
        if not file_id:
            return self.fail(422, req_id, "validation_error", "file_id is required")
        if not isinstance(file_id, str):
            return self.fail(422, req_id, "validation_error", "file_id must be a string")
        rec = self.store.get_file(file_id)
        if rec is None:
            return self.fail(422, req_id, "validation_error", "unknown file_id")
        try:
            data = self.do_ocr(rec, input_kind, opts, ocr_norm)
        except WorkerBusyError as exc:
            return self.fail(503, req_id, "model_unavailable", str(exc))
        except Exception as exc:
            return self.fail(500, req_id, "ocr_failed", str(exc))
        return self.ok(req_id, data["result"], data.get("usage"))

    def paddleocr_available(self):
        model = getattr(self.cfg.models, "paddleocr_model", "")
        mmproj = getattr(self.cfg.models, "paddleocr_mmproj", "")
        return bool(model and mmproj and os.path.isfile(model) and os.path.isfile(mmproj))

    def _encode_crop(self, crop_path, max_side=1024):
        from PIL import Image
        img = Image.open(crop_path).convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = float(max_side) / max(w, h)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        return base64.b64encode(buf.getvalue()).decode(), w, h

    def _paddle_ocr_with_inst(self, inst, crop_path):
        from .llama_manager import mmocr_chat_completion
        b64, _, _ = self._encode_crop(crop_path)
        res = mmocr_chat_completion(inst, b64, prompt="OCR:", max_tokens=512, temperature=0.0, timeout=60.0)
        return (res.get("content") or "").strip(), int(res.get("latency_ms") or 0)

    def _paddle_ocr_crop_path(self, crop_path):
        name = getattr(self.cfg.models, "paddleocr", PADDLE_OCR)
        inst = self.models.acquire(name, exclusive=False)
        try:
            return self._paddle_ocr_with_inst(inst, crop_path)
        finally:
            try:
                self.models.release(inst)
            except Exception:
                pass

    def _paddle_page(self, image_path, out_dir, opts):
        base = self.ml.detect_page(image_path, out_dir, opts)
        blocks = base.get("blocks") or []
        paddle_ms = 0
        crops = [wb for wb in blocks if wb.get("crop") and os.path.isfile(wb.get("crop") or "")]
        if crops:
            name = getattr(self.cfg.models, "paddleocr", PADDLE_OCR)
            inst = self.models.acquire(name, exclusive=False)
            try:
                for wb in crops:
                    try:
                        text, ms = self._paddle_ocr_with_inst(inst, wb["crop"])
                        paddle_ms += ms
                    except Exception:
                        text = ""
                    wb["text"] = text
                    wb["status"] = "ok" if text else "empty"
                    wb["model"] = PADDLE_OCR
            finally:
                try:
                    self.models.release(inst)
                except Exception:
                    pass
        for wb in blocks:
            wb.setdefault("text", "")
            wb.setdefault("status", "empty")
            wb["model"] = PADDLE_OCR
        usage = dict(base.get("usage") or {})
        usage["paddle_ms"] = paddle_ms
        base["usage"] = usage
        return base

    def _paddle_crop(self, image_path):
        from PIL import Image
        img = Image.open(image_path)
        w, h = img.size
        text = ""
        ms = 0
        try:
            text, ms = self._paddle_ocr_crop_path(image_path)
        except Exception:
            text = ""
        return {
            "width": w,
            "height": h,
            "mask": "",
            "blocks": [{
                "id": "b0",
                "bbox": {"x": 0.0, "y": 0.0, "w": float(w), "h": float(h)},
                "confidence": 1.0,
                "order": 0,
                "text": text,
                "status": "ok" if text else "empty",
                "model": PADDLE_OCR,
            }],
            "usage": {"ocr_ms": ms, "total_ms": ms, "blocks": 1},
        }

    def _hayai_page(self, image_path, out_dir, opts):
        resp = self.ml.ocr_page(image_path, out_dir, opts)
        if (not resp.get("blocks")) and max(int(resp.get("width", 0)), int(resp.get("height", 0))) <= 400:
            try:
                fallback = self.ml.ocr_crop(image_path, out_dir, opts)
                if fallback.get("blocks"):
                    fb_usage = fallback.get("usage") or {}
                    fb_usage["fallback_crop"] = True
                    fallback["usage"] = fb_usage
                    resp = fallback
            except Exception:
                pass
        return resp

    def do_ocr(self, rec, input_kind, opts, ocr_model):
        ocr_model = ocr_model if ocr_model == PADDLE_OCR else "hayai"
        token = new_id("ocr")
        work_dir = os.path.join(self.cfg.paths.files, "ocr", token)
        os.makedirs(work_dir, exist_ok=True)
        started = time.monotonic()
        try:
            if input_kind == "crop":
                if ocr_model == PADDLE_OCR:
                    resp = self._paddle_crop(rec["path"])
                else:
                    resp = self.ml.ocr_crop(rec["path"], work_dir, opts)
            else:
                if ocr_model == PADDLE_OCR:
                    resp = self._paddle_page(rec["path"], work_dir, opts)
                else:
                    resp = self._hayai_page(rec["path"], work_dir, opts)
            width = int(resp.get("width") or 0)
            height = int(resp.get("height") or 0)
            page = {"index": 0, "file_id": rec["file_id"], "width": width, "height": height, "mask_present": False}
            mask_url = ""
            mask_path = resp.get("mask") or ""
            if mask_path and os.path.isfile(mask_path):
                try:
                    ext = os.path.splitext(mask_path)[1] or ".png"
                    persist_dir = os.path.join(self.cfg.paths.files, "ocr")
                    os.makedirs(persist_dir, exist_ok=True)
                    persist_path = os.path.join(persist_dir, token + "_mask" + ext)
                    shutil.copyfile(mask_path, persist_path)
                    mask_rec = self.build_generated_file(token + "_mask" + ext, persist_path, width, height)
                    self.store.save_file(mask_rec)
                    mask_url = "/v1/files/" + mask_rec["file_id"]
                    page["mask_url"] = mask_url
                    page["mask_present"] = True
                except Exception:
                    mask_url = ""
            blocks = []
            has_text = False
            for wb in resp.get("blocks") or []:
                text = wb.get("text") or ""
                status = wb.get("status") or ""
                if not status:
                    status = "empty" if not text.strip() else "ok"
                if text.strip():
                    has_text = True
                try:
                    blocks.append({
                        "id": wb.get("id", ""),
                        "page": 0,
                        "bbox": normalize_bbox(wb.get("bbox")),
                        "text": text,
                        "confidence": float(wb.get("confidence") or 0.0),
                        "order": int(wb.get("order") or 0),
                        "status": status,
                        "model": wb.get("model") or ocr_model,
                    })
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"invalid worker OCR block: {exc}")
            blocks = apply_reading_order(blocks, width)
            usage = dict(resp.get("usage") or {})
            usage["total_ms"] = int((time.monotonic() - started) * 1000)
            usage["blocks"] = len(blocks)
            result = {
                "status": "ok" if has_text else "empty",
                "model": ocr_model,
                "blocks": blocks,
                "pages": [page],
                "mask": mask_url,
            }
            return {"result": result, "usage": usage}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
