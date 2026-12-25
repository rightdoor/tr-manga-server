"""Pure layout helpers for clustering, kinsoku wrapping, vertical tokens, HarfBuzz shaping, and bubble regions."""
import math

import numpy as np
from PIL import Image

try:
    import uharfbuzz as _hb
except Exception:
    _hb = None

EPS = 1e-6
VERTICAL_PUNCT = {
    "，": "︐", "、": "︑", "。": "︒", "：": "︓", "；": "︔", "！": "︕", "？": "︖",
    "…": "︙", "—": "︱", "（": "︵", "）": "︶", "「": "﹁", "」": "﹂",
    "『": "﹃", "』": "﹄", "《": "︽", "》": "︾", "〈": "︿", "〉": "﹀",
    "【": "︻", "】": "︼", "“": "﹁", "”": "﹂",
}
LINE_START_FORBIDDEN = set("。、，．,.！？!?：；:;…‥ー—～〜」』）】〕〉》”’»")
LINE_START_FORBIDDEN |= set("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ")
LINE_END_FORBIDDEN = set("「『（【〔〈《“‘«")
ROTATE_VERTICAL = set("ー〜～―‐-")
ASCII_PUNCT = "!?.,:;'\"-%"


def gray_array(img):
    return np.asarray(img.convert("L"), dtype=np.float32)


def rect_area(rect):
    return max(0.0, float(rect[2])) * max(0.0, float(rect[3]))


def expand_rect(rect, pad_x, pad_y=None):
    if pad_y is None:
        pad_y = pad_x
    x, y, w, h = [float(v) for v in rect]
    return (x - pad_x, y - pad_y, w + 2.0 * pad_x, h + 2.0 * pad_y)


def shrink_rect(rect, pad_x, pad_y=None):
    if pad_y is None:
        pad_y = pad_x
    x, y, w, h = [float(v) for v in rect]
    nx = min(x + pad_x, x + w / 2.0)
    ny = min(y + pad_y, y + h / 2.0)
    nx2 = max(x + w - pad_x, x + w / 2.0)
    ny2 = max(y + h - pad_y, y + h / 2.0)
    return (nx, ny, max(0.0, nx2 - nx), max(0.0, ny2 - ny))


def union_rect(rects):
    rects = list(rects)
    x1 = min(float(r[0]) for r in rects)
    y1 = min(float(r[1]) for r in rects)
    x2 = max(float(r[0]) + float(r[2]) for r in rects)
    y2 = max(float(r[1]) + float(r[3]) for r in rects)
    return (x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))


def clamp_rect(rect, width, height):
    x, y, w, h = [float(v) for v in rect]
    x1 = max(0.0, min(float(width), x))
    y1 = max(0.0, min(float(height), y))
    x2 = max(x1, min(float(width), x + max(0.0, w)))
    y2 = max(y1, min(float(height), y + max(0.0, h)))
    return (x1, y1, x2 - x1, y2 - y1)


def intersection_area(a, b):
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy2 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _angle_diff(a, b):
    d = abs((float(a) - float(b)) % 360.0)
    return min(d, 360.0 - d)


def boxes_should_merge(a, b):
    ax, ay, aw, ah, aa = [float(v) for v in a]
    bx, by, bw, bh, ba = [float(v) for v in b]
    if min(aw, ah, bw, bh) <= 0.0 or _angle_diff(aa, ba) > 12.0:
        return False
    x_ov = min(ax + aw, bx + bw) - max(ax, bx)
    y_ov = min(ay + ah, by + bh) - max(ay, by)
    area_a = aw * ah
    area_b = bw * bh
    if x_ov > 0.0 and y_ov > 0.0:
        inter = x_ov * y_ov
        if inter / max(EPS, area_a + area_b - inter) >= 0.12:
            return True
        if inter >= 0.55 * min(area_a, area_b) and max(area_a, area_b) <= 4.0 * min(area_a, area_b) + 64.0:
            return True
        dx = abs((ax + aw / 2.0) - (bx + bw / 2.0))
        dy = abs((ay + ah / 2.0) - (by + bh / 2.0))
        return dx <= 0.35 * max(aw, bw) and dy <= 0.35 * max(ah, bh) and max(area_a, area_b) <= 6.0 * min(area_a, area_b) + 64.0
    if y_ov <= 0.0 and x_ov > 0.0:
        gy = -y_ov
        if gy > 0.22 * min(ah, bh) + 2.0:
            return False
        if x_ov < 0.4 * min(aw, bw):
            return False
        if max(aw, bw) > 2.8 * min(aw, bw) + 8.0:
            return False
        if max(ah, bh) > 2.6 * min(ah, bh) + 8.0:
            return False
        return True
    if x_ov <= 0.0 and y_ov > 0.0:
        gx = -x_ov
        if gx > 0.25 * min(aw, bw) + 2.0:
            return False
        if y_ov < 0.3 * min(ah, bh):
            return False
        if max(ah, bh) > 3.2 * min(ah, bh) + 8.0:
            return False
        if max(aw, bw) > 2.4 * min(aw, bw) + 8.0:
            return False
        return True
    gx = -x_ov
    gy = -y_ov
    if gx <= 0.25 * min(aw, bw) + 2.0 and gy <= 0.25 * min(ah, bh) + 2.0:
        return max(aw, bw) <= 2.5 * min(aw, bw) + 8.0 and max(ah, bh) <= 2.5 * min(ah, bh) + 8.0
    return False


def build_groups(entries):
    count = len(entries)
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    geoms = []
    for entry in entries:
        x, y, w, h = [float(v) for v in entry["rect"]]
        geoms.append((x, y, w, h, float(entry.get("angle") or 0.0)))
    order = sorted(range(count), key=lambda i: (geoms[i][0], i))
    for pos in range(count):
        i = order[pos]
        gi = geoms[i]
        if gi[2] <= 0.0 or gi[3] <= 0.0:
            continue
        limit_x = gi[0] + gi[2] * 1.25 + 2.0
        for k in range(pos + 1, count):
            j = order[k]
            gj = geoms[j]
            if gj[0] > limit_x:
                break
            if gj[2] <= 0.0 or gj[3] <= 0.0:
                continue
            if boxes_should_merge(gi, gj):
                ri = find(i)
                rj = find(j)
                if ri != rj:
                    parent[rj] = ri
    buckets = {}
    for i in range(count):
        buckets.setdefault(find(i), []).append(i)
    groups = []
    for root in sorted(buckets, key=lambda r: min(buckets[r])):
        indices = buckets[root]
        rect = union_rect(entries[i]["rect"] for i in indices)
        sin_sum = sum(math.sin(math.radians(float(entries[i].get("angle") or 0.0))) for i in indices)
        cos_sum = sum(math.cos(math.radians(float(entries[i].get("angle") or 0.0))) for i in indices)
        angle = math.degrees(math.atan2(sin_sum, cos_sum)) if indices else 0.0
        vertical = rect[3] > rect[2] * 1.15

        def center(i):
            r = entries[i]["rect"]
            return (float(r[0]) + float(r[2]) / 2.0, float(r[1]) + float(r[3]) / 2.0)

        if vertical:
            ordered = sorted(indices, key=lambda i: (-center(i)[0], center(i)[1], i))
        else:
            ordered = sorted(indices, key=lambda i: (center(i)[1], center(i)[0], i))
        groups.append({
            "indices": ordered,
            "rect": rect,
            "angle": angle,
            "vertical": vertical,
        })
    return groups


def _is_ascii_word_char(ch):
    return ord(ch) < 128 and (ch.isalnum() or ch in "_'%-")


def tokenize_horizontal(text):
    tokens = []
    buf = ""
    for ch in str(text).replace("\r", ""):
        if _is_ascii_word_char(ch):
            buf += ch
            continue
        if buf:
            tokens.append(buf)
            buf = ""
        tokens.append(ch)
    if buf:
        tokens.append(buf)
    return tokens


def kinsoku_ok(left, right):
    if not left or not right:
        return True
    lch = left[-1]
    rch = right[0]
    if lch.isspace() or rch.isspace():
        return True
    if rch in LINE_START_FORBIDDEN:
        return False
    if lch in LINE_END_FORBIDDEN:
        return False
    if ord(lch) < 128 and ord(rch) < 128 and lch.isalnum() and rch.isalnum():
        return False
    return True


def _token_breaks(tokens):
    n = len(tokens)
    breaks = [True] * (n + 1)
    for k in range(1, n):
        breaks[k] = kinsoku_ok(tokens[k - 1], tokens[k])
    return breaks


def _min_lines(widths, breaks, limit):
    n = len(widths)
    prefix = [0.0] * (n + 1)
    for i, width in enumerate(widths):
        prefix[i + 1] = prefix[i] + width
    inf = 10 ** 9
    dp = [inf] * (n + 1)
    dp[0] = 0
    for j in range(1, n + 1):
        if j < n and not breaks[j]:
            continue
        best = inf
        for i in range(j - 1, -1, -1):
            if i > 0 and not breaks[i]:
                continue
            width = prefix[j] - prefix[i]
            if width > limit + EPS:
                break
            if dp[i] + 1 < best:
                best = dp[i] + 1
        dp[j] = best
    return dp[n]


def _best_partition(widths, breaks, limit, line_count):
    n = len(widths)
    prefix = [0.0] * (n + 1)
    for i, width in enumerate(widths):
        prefix[i + 1] = prefix[i] + width
    inf = float("inf")
    target = prefix[n] / float(line_count)
    prev_cost = [inf] * (n + 1)
    prev_cost[0] = 0.0
    parents = [[-1] * (n + 1) for _ in range(line_count + 1)]
    for line in range(1, line_count + 1):
        cur_cost = [inf] * (n + 1)
        for j in range(1, n + 1):
            if j < n and not breaks[j]:
                continue
            best_cost = inf
            best_i = -1
            for i in range(j - 1, -1, -1):
                if i > 0 and not breaks[i]:
                    continue
                width = prefix[j] - prefix[i]
                if width > limit + EPS:
                    break
                if prev_cost[i] == inf:
                    continue
                cost = prev_cost[i] + (width - target) ** 2
                if cost < best_cost:
                    best_cost = cost
                    best_i = i
            cur_cost[j] = best_cost
            parents[line][j] = best_i
        prev_cost = cur_cost
    if parents[line_count][n] < 0:
        return None
    segments = []
    j = n
    for line in range(line_count, 0, -1):
        i = parents[line][j]
        if i < 0:
            return None
        segments.append((i, j))
        j = i
    segments.reverse()
    return segments


def _balanced_partition(widths, breaks, max_extent):
    n = len(widths)
    if n == 0:
        return []
    if max(widths) > max_extent + EPS:
        return None
    line_count = _min_lines(widths, breaks, max_extent)
    if line_count >= 10 ** 9:
        return None
    lo = max(widths)
    hi = float(max_extent)
    for _ in range(28):
        if hi - lo <= 0.01:
            break
        mid = (lo + hi) / 2.0
        if _min_lines(widths, breaks, mid) <= line_count:
            hi = mid
        else:
            lo = mid
    segments = _best_partition(widths, breaks, hi + 0.05, line_count)
    if segments is None:
        segments = _best_partition(widths, breaks, max_extent + EPS, line_count)
    return segments


def balanced_wrap(text, measure, max_w):
    if max_w <= 0:
        return None
    lines = []
    for para in str(text).replace("\r", "").split("\n"):
        para = para.strip()
        if not para:
            continue
        tokens = tokenize_horizontal(para)
        widths = [float(measure(token)) for token in tokens]
        breaks = _token_breaks(tokens)
        segments = _balanced_partition(widths, breaks, float(max_w))
        if segments is None:
            return None
        for start, end in segments:
            line = "".join(tokens[start:end]).strip()
            if line:
                lines.append(line)
    return lines


def wrap_forced(text, measure, max_w):
    lines = []
    for para in str(text).replace("\r", "").split("\n"):
        para = para.strip()
        if not para:
            continue
        cur = ""
        for ch in para:
            if cur and measure(cur + ch) > max_w:
                lines.append(cur.rstrip())
                cur = ch.lstrip()
            else:
                cur += ch
        if cur.strip():
            lines.append(cur.strip())
    return lines


def build_vertical_units(text):
    tokens = []

    def flush(buf):
        if buf:
            tokens.append((buf, buf))
            return ""
        return buf

    buf = ""
    for ch in str(text).replace("\r", ""):
        if ch == "\n":
            buf = flush(buf)
            tokens.append(("\n", "\n"))
        elif ch.isspace():
            buf = flush(buf)
            tokens.append((" ", " "))
        elif ord(ch) < 128 and (ch.isalnum() or ch in ASCII_PUNCT):
            buf += ch
        else:
            buf = flush(buf)
            tokens.append((VERTICAL_PUNCT.get(ch, ch), ch))
    flush(buf)
    return tokens


def vertical_tokens(text):
    return [display for display, source in build_vertical_units(text) if source != "\n"]


def vertical_paragraphs(text):
    paragraphs = []
    current = []
    for unit in build_vertical_units(text):
        if unit[0] == "\n":
            if current:
                paragraphs.append(current)
            current = []
        else:
            current.append(unit)
    if current:
        paragraphs.append(current)
    return paragraphs


def _trim_space_units(units):
    start = 0
    end = len(units)
    while start < end and units[start][0] == " ":
        start += 1
    while end > start and units[end - 1][0] == " ":
        end -= 1
    return units[start:end]


def vertical_breaks(units):
    n = len(units)
    breaks = [True] * (n + 1)
    for k in range(1, n):
        left = units[k - 1][1]
        right = units[k][1]
        if left.isspace() or right.isspace():
            breaks[k] = True
        else:
            breaks[k] = kinsoku_ok(left[-1], right[0])
    return breaks


def is_ascii_unit(unit):
    source = unit[1]
    return bool(source) and all(ord(ch) < 128 for ch in source) and not source.isspace()


def vertical_token_height(unit, size, font):
    display, source = unit
    if display == " " or not source:
        return float(size) * 0.45
    if is_ascii_unit(unit):
        return max(float(size), float(font.getlength(source)))
    return float(size) * 1.02


def vertical_columns_for_size(text, font, size, max_h, max_cols=None):
    columns = []
    for para in vertical_paragraphs(text):
        units = _trim_space_units(para)
        if not units:
            continue
        heights = [vertical_token_height(unit, size, font) for unit in units]
        breaks = vertical_breaks(units)
        line_count = _min_lines(heights, breaks, float(max_h))
        if line_count >= 10 ** 9:
            return None
        remaining = None if max_cols is None else max_cols - len(columns)
        if remaining is not None and line_count > remaining:
            return None
        extra_limit = 2 if remaining is None else max(0, min(2, remaining - line_count))
        candidates = []
        for count in range(line_count, line_count + extra_limit + 1):
            segments = _best_partition(heights, breaks, float(max_h) + EPS, count)
            if not segments:
                continue
            col_heights = [sum(heights[start:end]) for start, end in segments]
            candidates.append((count, segments, max(col_heights) - min(col_heights), max(col_heights)))
        if not candidates:
            return None
        base = candidates[0]
        chosen = base
        for candidate in candidates[1:]:
            if candidate[2] < chosen[2] - 0.5 and candidate[3] <= base[3] + EPS:
                chosen = candidate
        segments = chosen[1]
        for start, end in segments:
            chunk = units[start:end]
            chunk_heights = heights[start:end]
            trim_start = 0
            trim_end = len(chunk)
            while trim_start < trim_end and chunk[trim_start][0] == " ":
                trim_start += 1
            while trim_end > trim_start and chunk[trim_end - 1][0] == " ":
                trim_end -= 1
            chunk = chunk[trim_start:trim_end]
            chunk_heights = chunk_heights[trim_start:trim_end]
            if chunk:
                columns.append(list(zip(chunk, chunk_heights)))
    return columns


def unrotate_dimensions(width, height, angle):
    w = float(width)
    h = float(height)
    angle = abs(float(angle)) % 90.0
    if angle > 45.0:
        angle = 90.0 - angle
    if angle <= 1e-6:
        return (w, h)
    rad = math.radians(angle)
    c = math.cos(rad)
    s = math.sin(rad)
    denom = c * c - s * s
    if denom < 0.25:
        side = min(w, h)
        return (max(0.0, side), max(0.0, side))
    uw = (w * c - h * s) / denom
    uh = (h * c - w * s) / denom
    if uw <= 0.0 or uh <= 0.0:
        return (min(w, max(1.0, w * c)), min(h, max(1.0, h * c)))
    return (min(w, uw), min(h, uh))


class VerticalShaper:
    def __init__(self, font_path):
        self.available = False
        self.font_path = font_path
        self._face = None
        self._font = None
        self._cache = {}
        if _hb is None or not font_path or not hasattr(_hb, "RasterDraw"):
            return
        try:
            blob = _hb.Blob.from_file_path(font_path)
            self._face = _hb.Face(blob)
            self._font = _hb.Font(self._face)
            self.available = True
        except Exception:
            self.available = False

    def shape_glyphs(self, text, size):
        if not self.available or not text:
            return []
        key = (str(text), int(size))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        hb_font = self._font
        hb_font.scale = (int(size), int(size))
        buf = _hb.Buffer()
        buf.add_str(str(text))
        buf.direction = "ttb"
        buf.script = "Hani"
        buf.language = "ja"
        _hb.shape(hb_font, buf, {"vert": True, "vrt2": True})
        glyphs = []
        pen_x = 0.0
        pen_y = 0.0
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            raster = _hb.RasterDraw()
            raster.transform = (1.0, 0.0, 0.0, -1.0, pen_x + pos.x_offset, -(pen_y + pos.y_offset))
            raster.draw_glyph(hb_font, info.codepoint)
            image = raster.render()
            if image is not None:
                ex = image.extents
                if ex.width > 0 and ex.height > 0:
                    raw = np.frombuffer(image.buffer, dtype=np.uint8).reshape(ex.height, ex.stride)[:, :ex.width]
                    glyphs.append({
                        "gid": int(info.codepoint),
                        "mask": raw.copy(),
                        "x": int(ex.x_origin),
                        "y": int(ex.y_origin),
                    })
            pen_x += pos.x_advance
            pen_y += pos.y_advance
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = glyphs
        return glyphs


def _component_labels(binary):
    height, width = binary.shape
    parent = []
    runs = []
    prev_runs = []
    for y in range(height):
        row = binary[y].astype(np.int8)
        diff = np.diff(np.concatenate(([0], row, [0])))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        current = []
        p = 0
        for x1, x2 in zip(starts.tolist(), ends.tolist()):
            label = None
            while p < len(prev_runs) and prev_runs[p][1] <= x1:
                p += 1
            q = p
            while q < len(prev_runs) and prev_runs[q][0] < x2:
                other = prev_runs[q][2]
                while parent[other] != other:
                    parent[other] = parent[parent[other]]
                    other = parent[other]
                if label is None:
                    label = other
                else:
                    root = label
                    while parent[root] != root:
                        parent[root] = parent[parent[root]]
                        root = parent[root]
                    if root != other:
                        parent[other] = root
                        label = root
                q += 1
            if label is None:
                label = len(parent)
                parent.append(label)
            current.append((x1, x2, label))
            runs.append((x1, x2, y, label))
        prev_runs = current
    roots = [0] * len(parent)
    for i in range(len(parent)):
        root = i
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        roots[i] = root
    return roots, runs


def median_luma(img, rect):
    x, y, w, h = [int(round(float(v))) for v in rect]
    x1 = max(0, min(img.width - 1, x))
    y1 = max(0, min(img.height - 1, y))
    x2 = max(x1 + 1, min(img.width, x + max(1, w)))
    y2 = max(y1 + 1, min(img.height, y + max(1, h)))
    crop = np.asarray(img.crop((x1, y1, x2, y2)).convert("L"), dtype=np.float32)
    return float(np.median(crop)) if crop.size else 255.0


def _trim_clear_rect(gray, rect, base, coverage=0.9, max_trim=0.32, tolerance=46.0):
    height, width = gray.shape
    ix1 = max(0, int(math.floor(rect[0])))
    iy1 = max(0, int(math.floor(rect[1])))
    ix2 = min(width, max(ix1 + 1, int(math.ceil(rect[0] + rect[2]))))
    iy2 = min(height, max(iy1 + 1, int(math.ceil(rect[1] + rect[3]))))
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw < 8 or ih < 8:
        return rect
    x1, y1, x2, y2 = ix1, iy1, ix2, iy2
    limit_x = int(round(iw * max_trim))
    limit_y = int(round(ih * max_trim))
    for _ in range(12):
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            break
        ok = np.abs(crop - base) <= tolerance
        row_cov = ok.mean(axis=1)
        col_cov = ok.mean(axis=0)
        rows = np.flatnonzero(row_cov >= coverage)
        cols = np.flatnonzero(col_cov >= coverage)
        if len(rows) < 2 or len(cols) < 2:
            break
        ny1 = max(y1, min(y1 + int(rows[0]), iy1 + limit_y))
        ny2 = min(y2, max(y1 + int(rows[-1]) + 1, iy2 - limit_y))
        nx1 = max(x1, min(x1 + int(cols[0]), ix1 + limit_x))
        nx2 = min(x2, max(x1 + int(cols[-1]) + 1, ix2 - limit_x))
        if nx2 - nx1 < 8 or ny2 - ny1 < 8:
            break
        if (nx1, ny1, nx2, ny2) == (x1, y1, x2, y2):
            break
        x1, y1, x2, y2 = nx1, ny1, nx2, ny2
    tw = x2 - x1
    th = y2 - y1
    if tw < max(8, 0.45 * iw) or th < max(8, 0.45 * ih) or tw * th < 0.35 * iw * ih:
        return rect
    return (float(x1), float(y1), float(tw), float(th))


def estimate_bubble_region(img, box, obstacles=None, gray=None):
    width, height = img.size
    box = clamp_rect(box, width, height)
    x, y, w, h = box
    pad_x = max(2.0, w * 0.08)
    pad_y = max(2.0, h * 0.08)
    fallback = clamp_rect(expand_rect(box, pad_x, pad_y), width, height)
    if gray is None:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
    bx1 = int(math.floor(x))
    by1 = int(math.floor(y))
    bx2 = max(bx1 + 1, int(math.ceil(x + w)))
    by2 = max(by1 + 1, int(math.ceil(y + h)))
    box_pixels = gray[by1:by2, bx1:bx2]
    base = float(np.median(box_pixels)) if box_pixels.size else 255.0

    def rejected(polarity, reason):
        clear = _trim_clear_rect(gray, fallback, base)
        return {
            "region": clear, "full": clear, "bubble": clear,
            "detected": False, "fill": 0.0, "bg_luma": base, "polarity": polarity, "reason": reason,
        }

    polarity = "dark" if base < 128.0 else "light"
    if min(w, h) < 8.0:
        return rejected(polarity, "small box")
    reach = max(28, int(round(min(w, h) * 0.75)))
    wx1 = max(0, int(math.floor(x)) - reach)
    wy1 = max(0, int(math.floor(y)) - reach)
    wx2 = min(width, int(math.ceil(x + w)) + reach)
    wy2 = min(height, int(math.ceil(y + h)) + reach)
    if wx2 - wx1 < 8 or wy2 - wy1 < 8:
        return rejected(polarity, "small window")
    crop = gray[wy1:wy2, wx1:wx2]
    tolerance = 46.0
    allowed = np.abs(crop - base) <= tolerance
    lx1 = bx1 - wx1
    ly1 = by1 - wy1
    lx2 = bx2 - wx1
    ly2 = by2 - wy1
    roots, runs = _component_labels(allowed)
    if not runs:
        return rejected(polarity, "no runs")
    stats = {}
    for x1, x2, ry, label in runs:
        root = roots[label]
        length = x2 - x1
        in_x = max(0, min(x2, lx2) - max(x1, lx1))
        in_box = in_x if ly1 <= ry < ly2 else 0
        entry = stats.get(root)
        if entry is None:
            entry = [0, x1, x2 - 1, ry, ry, False, 0]
            stats[root] = entry
        entry[0] += length
        if x1 < entry[1]:
            entry[1] = x1
        if x2 - 1 > entry[2]:
            entry[2] = x2 - 1
        if ry > entry[4]:
            entry[4] = ry
        if ry == 0 or ry == crop.shape[0] - 1 or x1 == 0 or x2 == crop.shape[1]:
            entry[5] = True
        entry[6] += in_box
    chosen = None
    best_key = None
    for root, entry in stats.items():
        key = (entry[6], entry[0])
        if best_key is None or key > best_key:
            best_key = key
            chosen = (root, entry)
    root, entry = chosen
    area, cminx, cmaxx, cminy, cmaxy, touches, overlap = entry
    cw = cmaxx - cminx + 1
    ch = cmaxy - cminy + 1
    box_area = max(1.0, float(w * h))
    fill = area / float(max(1, cw * ch))
    coverage = overlap / box_area
    if touches and (cw > 0.9 * crop.shape[1] or ch > 0.9 * crop.shape[0]):
        return rejected(polarity, "touches window")
    if coverage < 0.35:
        return rejected(polarity, "coverage %.2f" % coverage)
    if cw * ch > box_area * 5.0 + 4000.0:
        return rejected(polarity, "too large %dx%d" % (cw, ch))
    if fill < 0.30:
        return rejected(polarity, "low fill %.2f" % fill)
    if cminx > lx1 + 0.15 * w + 4 or cminy > ly1 + 0.15 * h + 4:
        return rejected(polarity, "top-left coverage")
    if cmaxx < lx2 - 0.15 * w - 5 or cmaxy < ly2 - 0.15 * h - 5:
        return rejected(polarity, "bottom-right coverage")
    comp_bbox = (wx1 + cminx, wy1 + cminy, cw, ch)
    comp_area = float(cw * ch)
    for obstacle in obstacles or ():
        ox, oy, ow, oh = [float(v) for v in obstacle]
        obs = (ox - 2.0, oy - 2.0, ow + 4.0, oh + 4.0)
        inter = intersection_area(comp_bbox, obs)
        if inter > max(16.0, 0.05 * min(comp_area, max(1.0, ow * oh))):
            return rejected(polarity, "obstacle %.0f" % inter)
    inset = max(2.0, round(0.012 * min(cw, ch)))
    full = clamp_rect(shrink_rect(comp_bbox, inset), width, height)
    margin = max(4.0, min(14.0, round(0.045 * min(cw, ch))))
    safe = clamp_rect(shrink_rect(comp_bbox, margin), width, height)
    if safe[2] < w * 0.9 or safe[3] < h * 0.9:
        return rejected(polarity, "safe too small")
    sx, sy, sw, sh = [int(round(v)) for v in safe]
    sx = max(0, min(width - 1, sx))
    sy = max(0, min(height - 1, sy))
    sx2 = max(sx + 1, min(width, sx + max(1, sw)))
    sy2 = max(sy + 1, min(height, sy + max(1, sh)))
    bg_luma = float(np.median(gray[sy:sy2, sx:sx2])) if sx2 > sx and sy2 > sy else base
    return {
        "region": safe, "full": full, "bubble": comp_bbox,
        "detected": True, "fill": fill, "bg_luma": bg_luma, "polarity": "dark" if bg_luma < 128.0 else "light",
        "reason": "ok",
    }
