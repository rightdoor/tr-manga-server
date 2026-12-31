"""Clip a detector text mask to the final text block boxes so stray background art is preserved."""
import math

import numpy as np
from PIL import Image

MASK_PAD = 4


def clip_mask_to_blocks(mask, boxes, pad=MASK_PAD):
    if isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L")) > 127
    else:
        arr = np.asarray(mask)
        if arr.dtype != np.bool_:
            arr = arr > 127
    height, width = arr.shape
    keep = np.zeros((height, width), dtype=bool)
    for box in boxes or ():
        bb = box.get("bbox") if isinstance(box, dict) else box
        if isinstance(bb, dict):
            x, y, bw, bh = bb.get("x", 0.0), bb.get("y", 0.0), bb.get("w", 0.0), bb.get("h", 0.0)
        else:
            x, y, bw, bh = bb
        x1 = max(0, int(math.floor(float(x))) - pad)
        y1 = max(0, int(math.floor(float(y))) - pad)
        x2 = min(width, int(math.ceil(float(x) + float(bw))) + pad)
        y2 = min(height, int(math.ceil(float(y) + float(bh))) + pad)
        if x2 > x1 and y2 > y1:
            keep[y1:y2, x1:x2] = True
    out = (arr & keep).astype(np.uint8) * 255
    return Image.fromarray(out, mode="L")
