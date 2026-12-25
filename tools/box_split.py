"""Split a detected text box into independent blocks when text inside is separated by a large blank band."""
import math

import numpy as np

VERTICAL_ASPECT = 1.15
GAP_RATIO = 0.08
MIN_GAP_VERTICAL = 16.0
MIN_GAP_HORIZONTAL = 20.0
MIN_BAND_RATIO = 0.12
MIN_SPAN_RATIO = 0.5
MIN_AREA_RATIO = 0.05
HORIZONTAL_MIN_LINES = 2


def _mask_array(mask):
    if hasattr(mask, "convert"):
        arr = np.asarray(mask.convert("L"))
    else:
        arr = np.asarray(mask)
    if arr.dtype == np.bool_:
        return arr
    if arr.size and int(arr.max()) > 1:
        return arr > 127
    return arr.astype(bool)


def _text_bands(occupied, gap_threshold):
    indexes = np.flatnonzero(occupied)
    if indexes.size == 0:
        return []
    bands = []
    start = int(indexes[0])
    prev = start
    for raw in indexes[1:].tolist():
        if raw - prev - 1 >= gap_threshold:
            bands.append((start, prev + 1))
            start = raw
        prev = raw
    bands.append((start, prev + 1))
    return bands


def _line_count(occupied, merge_gap):
    indexes = np.flatnonzero(occupied).tolist()
    if not indexes:
        return 0
    count = 1
    for a, b in zip(indexes, indexes[1:]):
        if b - a - 1 >= merge_gap:
            count += 1
    return count


def _split_vertical(crop, origin_x, origin_y, width, height, fallback):
    gap_threshold = max(MIN_GAP_VERTICAL, GAP_RATIO * height)
    occupied_y = crop.any(axis=1)
    bands = _text_bands(occupied_y, gap_threshold)
    if len(bands) < 2:
        return [fallback]
    occupied_x = np.flatnonzero(crop.any(axis=0))
    total_x_span = int(occupied_x[-1] - occupied_x[0] + 1)
    total_area = int(crop.sum())
    for start, end in bands:
        band_height = end - start
        if band_height < max(8.0, MIN_BAND_RATIO * height):
            return [fallback]
        sub = crop[start:end]
        sub_x = np.flatnonzero(sub.any(axis=0))
        if sub_x.size == 0:
            return [fallback]
        span = int(sub_x[-1] - sub_x[0] + 1)
        if span < MIN_SPAN_RATIO * total_x_span:
            return [fallback]
        if int(sub.sum()) < max(16, MIN_AREA_RATIO * total_area):
            return [fallback]
    count = len(bands)
    segments = []
    for index, (start, end) in enumerate(bands):
        seg_start = 0 if index == 0 else start
        seg_end = height if index == count - 1 else end
        if seg_end - seg_start < 4:
            return [fallback]
        segments.append((seg_start, seg_end))
    return [
        (float(origin_x), float(origin_y + seg_start), float(width), float(seg_end - seg_start))
        for seg_start, seg_end in segments
    ]


def _split_horizontal(crop, origin_x, origin_y, width, height, fallback):
    gap_threshold = max(MIN_GAP_HORIZONTAL, GAP_RATIO * width)
    occupied_x = crop.any(axis=0)
    bands = _text_bands(occupied_x, gap_threshold)
    if len(bands) < 2:
        return [fallback]
    occupied_y = np.flatnonzero(crop.any(axis=1))
    total_y_span = int(occupied_y[-1] - occupied_y[0] + 1)
    total_area = int(crop.sum())
    for start, end in bands:
        band_width = end - start
        if band_width < max(8.0, MIN_BAND_RATIO * width):
            return [fallback]
        sub = crop[:, start:end]
        sub_y = np.flatnonzero(sub.any(axis=1))
        if sub_y.size == 0:
            return [fallback]
        span = int(sub_y[-1] - sub_y[0] + 1)
        if span < MIN_SPAN_RATIO * total_y_span:
            return [fallback]
        if int(sub.sum()) < max(16, MIN_AREA_RATIO * total_area):
            return [fallback]
        merge_gap = max(4, int(round(0.03 * span)))
        if _line_count(sub.any(axis=1), merge_gap) < HORIZONTAL_MIN_LINES:
            return [fallback]
    count = len(bands)
    segments = []
    for index, (start, end) in enumerate(bands):
        seg_start = 0 if index == 0 else start
        seg_end = width if index == count - 1 else end
        if seg_end - seg_start < 4:
            return [fallback]
        segments.append((seg_start, seg_end))
    return [
        (float(origin_x + seg_start), float(origin_y), float(seg_end - seg_start), float(height))
        for seg_start, seg_end in segments
    ]


def split_box_rect(mask, rect):
    arr = _mask_array(mask)
    img_h, img_w = arr.shape
    x, y, w, h = [float(v) for v in rect]
    if w < 8 or h < 8:
        return [(x, y, w, h)]
    x1 = max(0, int(math.floor(x)))
    y1 = max(0, int(math.floor(y)))
    x2 = min(img_w, int(math.ceil(x + w)))
    y2 = min(img_h, int(math.ceil(y + h)))
    cw = x2 - x1
    ch = y2 - y1
    if cw < 8 or ch < 8:
        return [(x, y, w, h)]
    crop = arr[y1:y2, x1:x2]
    if not crop.any():
        return [(x, y, w, h)]
    fallback = (x, y, w, h)
    if ch > cw * VERTICAL_ASPECT:
        return _split_vertical(crop, x1, y1, cw, ch, fallback)
    return _split_horizontal(crop, x1, y1, cw, ch, fallback)
