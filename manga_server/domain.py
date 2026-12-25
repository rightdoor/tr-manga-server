"""Domain constants, identifiers, timestamps, and shared helpers for the stateless API."""
import math
import secrets
import time
from datetime import datetime, timezone

DEFAULT_PROFILE = "acgn-ja-zh"
REFINE_PROFILE = "acgn-ja-zh-refine"

MURASAKI = "murasaki-4b"
PADDLE_OCR = "paddleocr-vl-manga"


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def now_mono():
    return time.monotonic()


def new_id(prefix):
    return f"{prefix}_{secrets.token_hex(8)}"


def _bbox_number(value):
    if isinstance(value, bool):
        raise ValueError("invalid bbox")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid bbox")
    if not math.isfinite(number):
        raise ValueError("invalid bbox")
    return number


def bbox_obj(x=0.0, y=0.0, w=0.0, h=0.0, angle=0.0):
    out = {"x": _bbox_number(x), "y": _bbox_number(y), "w": _bbox_number(w), "h": _bbox_number(h)}
    angle_value = _bbox_number(angle)
    if angle_value:
        out["angle"] = angle_value
    return out


def apply_reading_order(blocks, img_w):
    if not blocks:
        return blocks
    items = []
    for i, b in enumerate(blocks):
        bb = b["bbox"]
        items.append({
            "idx": i,
            "cx": bb["x"] + bb["w"] / 2.0,
            "cy": bb["y"] + bb["h"] / 2.0,
            "w": bb["w"],
            "h": bb["h"],
            "original": i,
        })
    items.sort(key=lambda it: (-it["cx"], it["cy"]))
    cols = []
    for it in items:
        placed = False
        for col in cols:
            n = len(col["items"])
            mean_x = col["sum_x"] / n
            mean_w = col["sum_w"] / n
            min_w = min(mean_w, it["w"])
            max_w = max(mean_w, it["w"])
            if img_w > 0 and max_w > max(8.0, min_w) * 2.5 and max_w > float(img_w) * 0.35:
                continue
            tol = min_w * 0.35 if min_w >= 1 else float(img_w) * 0.04
            if img_w > 0:
                tol = min(tol, float(img_w) * 0.15)
            if abs(mean_x - it["cx"]) <= tol:
                col["items"].append(it)
                col["sum_x"] += it["cx"]
                col["sum_w"] += it["w"]
                placed = True
                break
        if not placed:
            cols.append({"items": [it], "sum_x": it["cx"], "sum_w": it["w"]})
    cols.sort(key=lambda c: -(c["sum_x"] / len(c["items"])))
    out = []
    order = 0
    for col in cols:
        col["items"].sort(key=lambda it: it["cy"])
        for it in col["items"]:
            b = dict(blocks[it["original"]])
            b["order"] = order
            order += 1
            out.append(b)
    return out


def summarize_translation_status(units):
    if not units:
        return "empty"
    ok_count = 0
    failed = 0
    empty = 0
    for u in units:
        st = u.get("status")
        if st == "ok":
            ok_count += 1
        elif st == "failed":
            failed += 1
        elif st == "empty":
            empty += 1
    if ok_count > 0 and failed > 0:
        return "partial"
    if ok_count > 0:
        return "ok"
    if failed == len(units):
        return "failed"
    if empty == len(units):
        return "empty"
    return "ok"
