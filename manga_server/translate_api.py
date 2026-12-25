"""Stateless translation handler: one-shot text translation without sessions or history reuse."""
import math
import time

from .domain import DEFAULT_PROFILE, new_id, summarize_translation_status
from .http_base import RequestError, parse_json_body
from .translator import translate_llama, translator_ready


def _temperature(value):
    if value is None:
        return 0.3
    if isinstance(value, bool):
        raise RequestError(422, "validation_error", "temperature must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise RequestError(422, "validation_error", "temperature must be a number")
    if not math.isfinite(number):
        raise RequestError(422, "validation_error", "temperature must be a number")
    return number


def _context_text(value):
    if value is None:
        return "", ""
    if not isinstance(value, str):
        return "", "context must be a string"
    return value, ""


def _glossary(value):
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise RequestError(422, "validation_error", "glossary must be an object of strings")
    return value


class TranslateMixin:
    def _select_translator(self, profile, model, req_id):
        from .translator import resolve_translator
        try:
            name = resolve_translator(profile, model)
        except ValueError as exc:
            return None, self.fail(422, req_id, "validation_error", str(exc))
        if not translator_ready(self.cfg, name):
            return None, self.fail(422, req_id, "validation_error", "translator model unavailable: " + name)
        return name, None

    def handle_translate_sync(self, req):
        req_id = new_id("req")
        if req.method.upper() != "POST":
            return self.fail(405, req_id, "method_not_allowed", "POST required")
        try:
            body = parse_json_body(req.body, 2 << 20)
        except RequestError as exc:
            return self.fail(400, req_id, "bad_request", exc.message)
        if not isinstance(body, dict):
            return self.fail(400, req_id, "bad_request", "invalid request body")
        segments = body.get("segments")
        if segments is None or (isinstance(segments, list) and len(segments) == 0):
            return self.fail(422, req_id, "validation_error", "segments is required")
        if not isinstance(segments, list) or not all(isinstance(s, dict) for s in segments):
            return self.fail(400, req_id, "bad_request", "invalid request body: segments must be an array of objects")
        if len(segments) > 100:
            return self.fail(422, req_id, "validation_error", "too many segments")
        profile = body.get("profile") or DEFAULT_PROFILE
        translator, err = self._select_translator(profile, body.get("model"), req_id)
        if err is not None:
            return err
        try:
            temperature = _temperature(body.get("temperature"))
            glossary = _glossary(body.get("glossary"))
        except RequestError as exc:
            return self.fail(exc.status, req_id, exc.code, exc.message)
        ctx_text, ctx_error = _context_text(body.get("context"))
        if ctx_error:
            return self.fail(422, req_id, "validation_error", ctx_error)
        units = []
        pending = []
        for i, seg in enumerate(segments):
            seg_id = seg.get("id") or f"seg_{i}"
            src = seg.get("text") if seg.get("text") is not None else (seg.get("src") or "")
            if not isinstance(src, str) or (seg.get("id") is not None and not isinstance(seg.get("id"), str)):
                return self.fail(400, req_id, "bad_request", "segment id and text must be strings")
            unit = {
                "id": seg_id, "src": src, "tgt": "", "lang": "zh-Hans", "status": "empty",
            }
            units.append(unit)
            if src.strip():
                pending.append((len(units) - 1, src))
        prompt = completion = total = failed = 0
        started = time.monotonic()
        if pending:
            try:
                inst = self.models.acquire(self.cfg.models.translator, False)
            except Exception as exc:
                return self.fail(503, req_id, "model_unavailable", str(exc))
            try:
                for ui, src in pending:
                    unit = units[ui]
                    try:
                        tgt, u2 = translate_llama(inst, src, profile, ctx_text, glossary, temperature)
                    except Exception:
                        unit["status"] = "failed"
                        failed += 1
                        continue
                    prompt += u2["prompt_tokens"]
                    completion += u2["completion_tokens"]
                    total += u2["total_tokens"]
                    if not tgt.strip():
                        unit["status"] = "empty"
                    else:
                        unit["tgt"] = tgt
                        unit["status"] = "ok"
            finally:
                self.models.release(inst)
        usage = {
            "prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": total, "failed": failed,
            "total_ms": int((time.monotonic() - started) * 1000),
        }
        result = {
            "profile": profile, "glossary_id": body.get("glossary_id") or "",
            "model": translator, "status": summarize_translation_status(units), "units": units,
        }
        return self.ok(req_id, result, usage)
