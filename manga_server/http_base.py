"""HTTP request/response primitives, JSON envelopes, multipart parsing, and small API parsers."""
import json
import math
import mimetypes
import re
from dataclasses import dataclass, field
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image

MAX_IMAGE_PIXELS = 100_000_000


class RequestError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass
class Request:
    method: str
    path: str
    raw_query: str
    headers: dict
    body: bytes

    @property
    def query(self):
        return parse_qs(self.raw_query, keep_blank_values=True)

    def query_one(self, key, default=""):
        vals = self.query.get(key)
        return vals[0] if vals else default

    def header(self, key, default=""):
        return self.headers.get(key.lower(), default)


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    headers: dict = field(default_factory=dict)


@dataclass
class FileResponse:
    path: str
    size: int
    content_type: str = "application/octet-stream"
    headers: dict = field(default_factory=dict)
    status: int = 200
    fh: object = None


def json_response(status, obj, headers=None):
    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hdrs = {"Content-Type": "application/json; charset=utf-8"}
    if headers:
        hdrs.update(headers)
    return Response(status=status, body=body, headers=hdrs)


def ok_envelope(request_id, result, usage=None):
    env = {"request_id": request_id, "status": "ok"}
    if result is not None:
        env["result"] = result
    if usage is not None:
        env["usage"] = usage
    return env


def error_envelope(request_id, code, message, details=""):
    env = {"request_id": request_id, "status": "failed"}
    err = {"code": code, "message": message}
    if details:
        err["details"] = details
    env["error"] = err
    return env


def ok_response(request_id, result, usage=None, status=200):
    return json_response(status, ok_envelope(request_id, result, usage))


def error_response(status, request_id, code, message, details=""):
    return json_response(status, error_envelope(request_id, code, message, details))


def parse_json_body(body, limit=4 << 20):
    if len(body) > limit:
        raise RequestError(400, "bad_request", "request body too large")
    if not body:
        raise RequestError(400, "bad_request", "empty request body")
    try:
        text = body.decode("utf-8")
        return json.loads(text)
    except Exception as exc:
        raise RequestError(400, "bad_request", f"invalid request body: {exc}")


def _parse_header_params(value):
    out = {}
    for part in value.split(";")[1:]:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip().lower()] = v.strip().strip('"')
    return out


def parse_multipart(content_type, body):
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type or "")
    if not match:
        raise RequestError(400, "bad_request", "invalid multipart form: missing boundary")
    boundary = (match.group(1) or match.group(2)).encode("utf-8")
    delim = b"--" + boundary
    fields = {}
    files = {}
    start = body.find(delim)
    if start < 0:
        return fields, files
    pos = start + len(delim)
    total = len(body)
    while pos < total:
        if body.startswith(b"--", pos):
            break
        if body.startswith(b"\r\n", pos):
            pos += 2
        elif body.startswith(b"\n", pos):
            pos += 1
        end = body.find(delim, pos)
        if end < 0:
            end = total
        next_pos = end + len(delim)
        header_end = body.find(b"\r\n\r\n", pos, end)
        sep_len = 4
        if header_end < 0:
            header_end = body.find(b"\n\n", pos, end)
            sep_len = 2
        if header_end < 0:
            pos = next_pos
            continue
        header_blob = body[pos:header_end]
        data_start = header_end + sep_len
        data_end = end
        if data_end - data_start >= 2 and body[data_end - 2:data_end] == b"\r\n":
            data_end -= 2
        elif data_end - data_start >= 1 and body[data_end - 1:data_end] == b"\n":
            data_end -= 1
        headers = {}
        for line in header_blob.decode("utf-8", "replace").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        disp = headers.get("content-disposition", "")
        params = _parse_header_params(disp)
        name = params.get("name", "")
        filename = params.get("filename")
        data = memoryview(body)[data_start:data_end]
        if filename is not None:
            files[name] = (filename, data)
        else:
            fields[name] = bytes(data).decode("utf-8", "replace")
        pos = next_pos
    return fields, files


def probe_image(path):
    with Image.open(path) as img:
        width, height = img.size
        fmt = img.format or ""
        img.verify()
    if width <= 0 or height <= 0:
        raise ValueError("invalid dimensions")
    if int(width) * int(height) > MAX_IMAGE_PIXELS:
        raise ValueError("image dimensions too large")
    return int(width), int(height), fmt


def image_size(path):
    width, height, _ = probe_image(path)
    return width, height


def mime_for(path, filename=""):
    for candidate in (path, filename):
        if candidate:
            ctype, _ = mimetypes.guess_type(candidate)
            if ctype:
                return ctype
    for candidate in (path, filename):
        if candidate:
            ext = "." + candidate.rsplit(".", 1)[-1].lower() if "." in candidate else ""
            if ext in (".png",):
                return "image/png"
            if ext in (".jpg", ".jpeg"):
                return "image/jpeg"
            if ext in (".gif",):
                return "image/gif"
            if ext in (".webp",):
                return "image/webp"
    return "application/octet-stream"


def _number_option(value, name, low=None, high=None):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if low is not None and number < low:
        raise ValueError(f"{name} must be between {low} and {high}")
    if high is not None and number > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def extract_ocr_options(opts):
    out = {}
    if opts is None:
        return out
    if not isinstance(opts, dict):
        raise ValueError("options must be an object")
    for key in ("conf_thresh", "nms_thresh"):
        if key in opts and opts[key] is not None:
            out[key] = _number_option(opts[key], key, 0.0, 1.0)
    if "max_patches" in opts and opts["max_patches"] is not None:
        value = opts["max_patches"]
        if isinstance(value, str):
            if value.strip().lower() != "auto":
                raise ValueError("max_patches must be a positive integer or 'auto'")
            out["max_patches"] = "auto"
        elif isinstance(value, bool):
            raise ValueError("max_patches must be a positive integer or 'auto'")
        else:
            number = _number_option(value, "max_patches")
            if number < 1 or int(number) != number:
                raise ValueError("max_patches must be a positive integer or 'auto'")
            out["max_patches"] = int(number)
    if "max_new_tokens" in opts and opts["max_new_tokens"] is not None:
        value = opts["max_new_tokens"]
        number = _number_option(value, "max_new_tokens")
        if number < 1 or int(number) != number:
            raise ValueError("max_new_tokens must be a positive integer")
        out["max_new_tokens"] = int(number)
    return out


def parse_float_or_none(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(str(value).strip())
    except (ValueError, OverflowError):
        return None


def decode_path(path):
    return unquote(urlparse(path).path)
