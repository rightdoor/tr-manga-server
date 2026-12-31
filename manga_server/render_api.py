"""Stateless render handler: one-shot inpaint and typeset over a client-supplied mask."""
import os
import shutil

from .domain import bbox_obj, new_id
from .http_base import RequestError, parse_json_body
from .ml_client import WorkerBusyError

OUTPUT_EXTENSIONS = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}
SOURCE_FORMATS = {"PNG": "png", "JPEG": "jpeg", "WEBP": "webp"}
MAX_OUTPUT_QUALITY = 95


def parse_output_options(raw_format, raw_quality, source_fmt=""):
    if raw_format is None:
        fmt = "png"
    elif not isinstance(raw_format, str):
        raise ValueError("output_format must be a string")
    else:
        fmt = raw_format.strip().lower()
        if fmt == "jpg":
            fmt = "jpeg"
        if fmt not in ("png", "jpeg", "webp", "original"):
            raise ValueError("unsupported output format: " + raw_format)
    if raw_quality is None:
        quality = MAX_OUTPUT_QUALITY
    elif isinstance(raw_quality, bool) or not isinstance(raw_quality, int) or not 1 <= raw_quality <= MAX_OUTPUT_QUALITY:
        raise ValueError("quality must be an integer between 1 and " + str(MAX_OUTPUT_QUALITY))
    else:
        quality = raw_quality
    if fmt == "original":
        fmt = SOURCE_FORMATS.get(str(source_fmt or "").upper(), "png")
    return fmt, quality


def encode_output(src_path, out_dir, stem, fmt, quality):
    if not src_path or not os.path.isfile(src_path) or fmt == "png":
        return src_path
    from PIL import Image
    with Image.open(src_path) as src:
        canvas = src.convert("RGB")
    dest = os.path.join(out_dir, stem + OUTPUT_EXTENSIONS[fmt])
    if fmt == "jpeg":
        canvas.save(dest, format="JPEG", quality=quality)
    else:
        canvas.save(dest, format="WEBP", quality=quality)
    return dest


def validate_mask(path, width=0, height=0):
    from PIL import Image
    try:
        with Image.open(path) as mask:
            mask.load()
            mode = mask.mode
            size = mask.size
    except Exception:
        return "invalid mask image"
    if mode not in ("L", "1"):
        return "mask must be a single-channel grayscale image"
    if width and height and size != (int(width), int(height)):
        return "mask size mismatch"
    return ""


def _normalize_translation_bbox(raw):
    if not isinstance(raw, dict):
        return None
    try:
        return bbox_obj(raw.get("x", 0.0), raw.get("y", 0.0), raw.get("w", 0.0), raw.get("h", 0.0), raw.get("angle", 0.0) or 0.0)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid bbox")


class RenderMixin:
    def handle_render_sync(self, req):
        req_id = new_id("req")
        if req.method.upper() != "POST":
            return self.fail(405, req_id, "method_not_allowed", "POST required")
        try:
            body = parse_json_body(req.body, 4 << 20)
        except RequestError as exc:
            return self.fail(400, req_id, "bad_request", exc.message)
        if not isinstance(body, dict):
            return self.fail(400, req_id, "bad_request", "invalid request body")
        mode = body.get("mode") or "inpaint_and_typeset"
        if mode not in ("inpaint_only", "inpaint_and_typeset", "typeset_only"):
            return self.fail(422, req_id, "validation_error", "mode must be inpaint_only, inpaint_and_typeset or typeset_only")
        file_id = body.get("file_id") or ""
        if file_id and not isinstance(file_id, str):
            return self.fail(422, req_id, "validation_error", "file_id must be a string")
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
        rec = self.store.get_file(file_id)
        if rec is None:
            return self.fail(422, req_id, "validation_error", "unknown file_id")
        raw_format = body.get("output_format")
        source_fmt = ""
        if isinstance(raw_format, str) and raw_format.strip().lower() == "original":
            try:
                from PIL import Image
                with Image.open(rec["path"]) as src:
                    source_fmt = src.format or ""
            except Exception:
                source_fmt = ""
        try:
            out_fmt, out_quality = parse_output_options(raw_format, body.get("quality"), source_fmt)
        except ValueError as exc:
            return self.fail(422, req_id, "validation_error", str(exc))
        out_ext = OUTPUT_EXTENSIONS[out_fmt]
        translations = body.get("translations")
        if translations is None:
            translations = []
        if not isinstance(translations, list) or not all(isinstance(t, dict) for t in translations):
            return self.fail(400, req_id, "bad_request", "translations must be an array of objects")
        if mode in ("inpaint_and_typeset", "typeset_only") and len(translations) == 0:
            return self.fail(422, req_id, "validation_error", "translations is required for " + mode)
        blocks = []
        for i, tr in enumerate(translations):
            raw_id = tr.get("id")
            if raw_id is not None and not isinstance(raw_id, str):
                return self.fail(422, req_id, "validation_error", "translation id must be a string")
            tid = raw_id or f"t{i}"
            try:
                bbox = _normalize_translation_bbox(tr.get("bbox"))
            except ValueError as exc:
                return self.fail(422, req_id, "validation_error", str(exc))
            if bbox is None:
                if len(translations) == 1 and rec.get("width") and rec.get("height"):
                    bbox = bbox_obj(0, 0, rec["width"], rec["height"])
                else:
                    return self.fail(422, req_id, "validation_error", "translation bbox is required")
            raw_tgt = tr.get("tgt")
            raw_text = tr.get("text")
            if raw_tgt is not None and not isinstance(raw_tgt, str):
                return self.fail(422, req_id, "validation_error", "translation text must be a string")
            if raw_text is not None and not isinstance(raw_text, str):
                return self.fail(422, req_id, "validation_error", "translation text must be a string")
            tgt = raw_tgt or raw_text or ""
            blocks.append({"id": tid, "bbox": bbox, "tgt": tgt})
        mask_path = ""
        raw_mask = body.get("mask")
        if raw_mask:
            if not isinstance(raw_mask, str):
                return self.fail(422, req_id, "validation_error", "mask is not accessible")
            mask_path = self.resolve_file_path(raw_mask)
            if not mask_path:
                return self.fail(422, req_id, "validation_error", "mask is not accessible")
            problem = validate_mask(mask_path, rec.get("width") or 0, rec.get("height") or 0)
            if problem:
                return self.fail(422, req_id, "validation_error", problem)
        rendered_id = new_id("render")
        out_dir = os.path.join(self.cfg.paths.files, "renders", "adhoc", rendered_id)
        os.makedirs(out_dir, exist_ok=True)
        generated = []
        try:
            resp = self.ml.render(rec["path"], mask_path, out_dir, mode, blocks, constrain=bool(body.get("constrain")))
            src_rendered = resp.get("rendered")
            rendered = encode_output(src_rendered, out_dir, rendered_id + "_" + mode, out_fmt, out_quality)
            rendered_rec = self.build_generated_file(
                rendered_id + "_" + mode + out_ext, rendered, resp.get("width"), resp.get("height")
            )
            generated.append(rendered_rec)
            items = resp.get("items") or []
            result = {
                "mode": mode, "status": "partial" if any(it.get("status") == "failed" for it in items) else "ok",
                "width": int(resp.get("width") or 0), "height": int(resp.get("height") or 0),
                "url": "/v1/files/" + rendered_rec["file_id"], "items": items,
            }
            erased = resp.get("erased") or ""
            if mode == "typeset_only":
                pass
            elif erased and erased != (src_rendered or ""):
                erased_out = encode_output(erased, out_dir, rendered_id + "_erased", out_fmt, out_quality)
                try:
                    er = self.build_generated_file(rendered_id + "_erased" + out_ext, erased_out, resp.get("width"), resp.get("height"))
                    generated.append(er)
                    result["erased_url"] = "/v1/files/" + er["file_id"]
                except Exception:
                    pass
            else:
                result["erased_url"] = result["url"]
            if resp.get("mask"):
                try:
                    mr = self.build_generated_file(rendered_id + "_mask.png", resp["mask"], resp.get("width"), resp.get("height"))
                    generated.append(mr)
                    result["mask_url"] = "/v1/files/" + mr["file_id"]
                except Exception:
                    pass
            self.store.save_files(generated)
        except WorkerBusyError as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            return self.fail(503, req_id, "model_unavailable", str(exc))
        except Exception as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            return self.fail(500, req_id, "render_failed", str(exc))
        return self.ok(req_id, result, resp.get("usage"))
