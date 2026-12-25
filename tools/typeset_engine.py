"""Pillow renderer for automatic manga typesetting with bubble regions, balanced wrapping, stroke, and rotation."""
import math

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from typeset_layout import (
    ROTATE_VERTICAL, VerticalShaper, balanced_wrap, build_groups, clamp_rect,
    estimate_bubble_region, expand_rect, gray_array, is_ascii_unit, median_luma, unrotate_dimensions,
    vertical_columns_for_size, vertical_token_height, wrap_forced,
)


def _rgba(rgb):
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), 255)


def _box_equal(a, b, eps=0.75):
    return all(abs(float(a[i]) - float(b[i])) <= eps for i in range(4))


class Typesetter:
    MIN_FONT = 10
    MAX_FONT = 200
    TIGHT_FACTOR = 1.05
    CRAMPED_FACTOR = 1.02

    def __init__(self, font_path):
        self.font_path = font_path
        self._fonts = {}
        self.shaper = VerticalShaper(font_path)
        self.last_meta = []

    def font(self, size):
        cached = self._fonts.get(size)
        if cached is not None:
            return cached
        try:
            font = ImageFont.truetype(self.font_path, size)
        except Exception:
            font = ImageFont.load_default()
        self._fonts[size] = font
        return font

    def strip_quotes(self, text):
        t = text.strip()
        if len(t) >= 2 and t[0] in "“\"「『" and t[-1] in "”\"」』":
            t = t[1:-1]
        return t

    def measure_h(self, text, font):
        if not text:
            return 0.0
        return float(font.getlength(text))

    def _colors(self, bg_luma):
        if bg_luma < 128.0:
            return (255, 255, 255), (0, 0, 0)
        return (0, 0, 0), (255, 255, 255)

    def _stroke(self, size):
        return 1 if size < 20 else 2

    def _pad(self, box):
        return max(3.0, min(8.0, min(float(box[2]), float(box[3])) * 0.04))

    def _horizontal_at(self, text, box, size, factor, forced=False):
        font = self.font(size)
        pad = self._pad(box)
        max_w = max(4.0, float(box[2]) - 2.0 * pad)
        max_h = max(4.0, float(box[3]) - 2.0 * pad)
        lines = balanced_wrap(text, font.getlength, max_w)
        if lines is None:
            if not forced:
                return None
            lines = wrap_forced(text, font.getlength, max_w)
        if not lines:
            return None
        widths = [float(font.getlength(line)) for line in lines]
        line_h = float(size) * factor
        fits = max(widths) <= max_w + 0.75 and len(lines) * line_h <= max_h + 0.75
        return {
            "font": font, "size": size, "lines": lines, "line_h": line_h,
            "pad": pad, "max_w": max_w, "max_h": max_h,
            "width": max(widths), "height": len(lines) * line_h, "fits": fits,
        }

    def _search_horizontal(self, text, box, factor):
        pad = self._pad(box)
        max_w = max(4.0, float(box[2]) - 2.0 * pad)
        max_h = max(4.0, float(box[3]) - 2.0 * pad)
        max_size = max(self.MIN_FONT, min(int(float(box[3]) * 0.62), int(float(box[2]) * 0.5) + 8, self.MAX_FONT))
        low = self.MIN_FONT
        high = max_size
        best = None
        while low <= high:
            mid = (low + high) // 2
            result = self._horizontal_at(text, box, mid, factor)
            if result is not None and result["fits"]:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        if best is None:
            return None
        return self._horizontal_at(text, box, best, factor)

    def _choose_horizontal(self, text, safe_box, full_box):
        result = self._search_horizontal(text, safe_box, 1.15)
        if result is not None:
            return safe_box, result, "normal"
        result = self._search_horizontal(text, safe_box, self.TIGHT_FACTOR)
        if result is not None:
            return safe_box, result, "tight"
        if not _box_equal(safe_box, full_box):
            result = self._search_horizontal(text, full_box, self.TIGHT_FACTOR)
            if result is not None:
                return full_box, result, "expanded"
        result = self._horizontal_at(text, full_box, self.MIN_FONT, self.CRAMPED_FACTOR, forced=True)
        if result is None:
            result = self._horizontal_at(text, full_box, self.MIN_FONT, 1.0, forced=True)
        return full_box, result, "overflow"

    def _draw_horizontal(self, patch, draw, text, safe_box, full_box, fill, stroke):
        box, result, stage = self._choose_horizontal(text, safe_box, full_box)
        if result is None:
            return True, {"size": self.MIN_FONT, "lines": 0, "stage": "empty"}
        overflow = not bool(result["fits"])
        bx, by, bw, bh = box
        pad = result["pad"]
        lines = result["lines"]
        line_h = result["line_h"]
        total_h = len(lines) * line_h
        cx = bx + bw / 2.0
        cy = by + pad + max(0.0, (float(bh) - 2.0 * pad - total_h) / 2.0) + line_h / 2.0
        size = result["size"]
        sw = self._stroke(size)
        fill4 = _rgba(fill)
        stroke4 = _rgba(stroke)
        for line in lines:
            draw.text((cx, cy), line, font=result["font"], fill=fill4, anchor="mm", stroke_width=sw, stroke_fill=stroke4)
            cy += line_h
        return overflow, {"size": size, "lines": len(lines), "line_h": line_h, "stage": stage}

    def _vertical_at(self, text, box, size, factor, forced=False):
        font = self.font(size)
        pad = self._pad(box)
        max_w = max(4.0, float(box[2]) - 2.0 * pad)
        max_h = max(4.0, float(box[3]) - 2.0 * pad)
        col_step = float(size) * factor
        columns = vertical_columns_for_size(text, font, size, max_h)
        if columns is None:
            if not forced:
                return None
            columns = []
            for para in str(text).replace("\r", "").split("\n"):
                chunk = []
                for ch in para.strip():
                    unit = (" ", " ") if ch.isspace() else (ch, ch)
                    chunk.append((unit, min(vertical_token_height(unit, size, font), max_h)))
                if chunk:
                    columns.append(chunk)
        if not columns:
            return None
        heights = [sum(h for _, h in col) for col in columns]
        total_w = len(columns) * col_step
        max_col_h = max(heights) if heights else 0.0
        fits = total_w <= max_w + 0.75 and max_col_h <= max_h + 0.75
        return {
            "font": font, "size": size, "columns": columns, "heights": heights,
            "col_step": col_step, "pad": pad, "max_w": max_w, "max_h": max_h,
            "width": total_w, "height": max_col_h, "fits": fits,
        }

    def _search_vertical(self, text, box, factor):
        max_size = max(self.MIN_FONT, min(int(float(box[2]) * 0.78), int(float(box[3]) * 0.45) + 8, self.MAX_FONT))
        low = self.MIN_FONT
        high = max_size
        best = None
        while low <= high:
            mid = (low + high) // 2
            result = self._vertical_at(text, box, mid, factor)
            if result is not None and result["fits"]:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        if best is None:
            return None
        return self._vertical_at(text, box, best, factor)

    def _choose_vertical(self, text, safe_box, full_box):
        result = self._search_vertical(text, safe_box, 1.15)
        if result is not None:
            return safe_box, result, "normal"
        result = self._search_vertical(text, safe_box, self.TIGHT_FACTOR)
        if result is not None:
            return safe_box, result, "tight"
        if not _box_equal(safe_box, full_box):
            result = self._search_vertical(text, full_box, self.TIGHT_FACTOR)
            if result is not None:
                return full_box, result, "expanded"
        result = self._vertical_at(text, full_box, self.MIN_FONT, self.CRAMPED_FACTOR, forced=True)
        return full_box, result, "overflow"

    def _paste_rgba(self, target, tile, left, top):
        x = int(round(left))
        y = int(round(top))
        sx1 = max(0, -x)
        sy1 = max(0, -y)
        sx2 = min(tile.width, target.width - x)
        sy2 = min(tile.height, target.height - y)
        if sx2 <= sx1 or sy2 <= sy1:
            return
        cropped = tile.crop((sx1, sy1, sx2, sy2))
        target.alpha_composite(cropped, (x + sx1, y + sy1))

    def _rotated_text_tile(self, text, font, size, fill, stroke, sw):
        length = float(font.getlength(text)) if text else float(size)
        tw = int(math.ceil(max(length, float(size) * 0.6))) + 2 * sw + 8
        th = int(size) + 2 * sw + 8
        tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(tile)
        tdraw.text((tw / 2.0, th / 2.0), text, font=font, fill=_rgba(fill), anchor="mm", stroke_width=sw, stroke_fill=_rgba(stroke))
        return tile.rotate(-90, expand=True, resample=Image.Resampling.BICUBIC)

    def _paste_glyph(self, patch, glyph, x, y, fill, stroke, sw):
        mask = Image.fromarray(glyph["mask"], mode="L")
        gx = int(round(x))
        gy = int(round(y))
        sx1 = max(0, -gx)
        sy1 = max(0, -gy)
        sx2 = min(mask.width, patch.width - gx)
        sy2 = min(mask.height, patch.height - gy)
        if sx2 <= sx1 or sy2 <= sy1:
            return
        px = gx + sx1
        py = gy + sy1
        mask = mask.crop((sx1, sy1, sx2, sy2))
        if sw > 0:
            stroke_mask = mask.filter(ImageFilter.MaxFilter(2 * sw + 1))
            patch.paste(_rgba(stroke), (px, py), stroke_mask)
        patch.paste(_rgba(fill), (px, py), mask)

    def _draw_vertical(self, patch, draw, text, safe_box, full_box, fill, stroke):
        box, result, stage = self._choose_vertical(text, safe_box, full_box)
        if result is None:
            return True, {"size": self.MIN_FONT, "cols": 0, "stage": "empty"}
        bx, by, bw, bh = box
        pad = result["pad"]
        size = result["size"]
        font = result["font"]
        columns = result["columns"]
        col_step = result["col_step"]
        total_w = result["width"]
        block_h = result["height"]
        left = bx + bw / 2.0 - total_w / 2.0
        top = by + pad + max(0.0, (float(bh) - 2.0 * pad - block_h) / 2.0)
        sw = self._stroke(size)
        fill4 = _rgba(fill)
        stroke4 = _rgba(stroke)
        for ci, col in enumerate(columns):
            cx = left + total_w - (ci + 0.5) * col_step
            y_cursor = top
            for (display, source), advance in col:
                cell_top = y_cursor
                center_y = y_cursor + advance / 2.0
                if display == " " or not source:
                    y_cursor += advance
                    continue
                unit = (display, source)
                if is_ascii_unit(unit):
                    tile = self._rotated_text_tile(source, font, size, fill, stroke, sw)
                    self._paste_rgba(patch, tile, cx - tile.width / 2.0, center_y - tile.height / 2.0)
                elif len(source) == 1 and source in ROTATE_VERTICAL:
                    tile = self._rotated_text_tile(source, font, size, fill, stroke, sw)
                    self._paste_rgba(patch, tile, cx - tile.width / 2.0, center_y - tile.height / 2.0)
                else:
                    glyphs = self.shaper.shape_glyphs(source, size) if self.shaper.available else []
                    if glyphs:
                        for glyph in glyphs:
                            self._paste_glyph(patch, glyph, cx + glyph["x"], cell_top + glyph["y"], fill, stroke, sw)
                    else:
                        draw.text((cx, center_y), display, font=font, fill=fill4, anchor="mm", stroke_width=sw, stroke_fill=stroke4)
                y_cursor += advance
        overflow = not bool(result["fits"])
        return overflow, {"size": size, "cols": len(columns), "col_step": col_step, "stage": stage}

    def _composite_patch(self, img, patch, rect, angle, constrain=False):
        if abs(angle) > 1.0:
            rotated = patch.rotate(-angle, expand=True, resample=Image.Resampling.BICUBIC)
            cx = float(rect[0]) + float(rect[2]) / 2.0
            cy = float(rect[1]) + float(rect[3]) / 2.0
            rx = int(round(cx - rotated.width / 2.0))
            ry = int(round(cy - rotated.height / 2.0))
            if constrain:
                x0, y0, w0, h0 = [int(round(float(v))) for v in rect]
                sx1 = max(0, x0 - rx)
                sy1 = max(0, y0 - ry)
                sx2 = min(rotated.width, x0 + w0 - rx)
                sy2 = min(rotated.height, y0 + h0 - ry)
                if sx2 <= sx1 or sy2 <= sy1:
                    return
                rotated = rotated.crop((sx1, sy1, sx2, sy2))
                rx += sx1
                ry += sy1
            self._composite_rgb(img, rotated, rx, ry)
        else:
            self._composite_rgb(img, patch, int(round(float(rect[0]))), int(round(float(rect[1]))))

    def _composite_rgb(self, base, tile, x, y):
        sx1 = max(0, -x)
        sy1 = max(0, -y)
        sx2 = min(tile.width, base.width - x)
        sy2 = min(tile.height, base.height - y)
        if sx2 <= sx1 or sy2 <= sy1:
            return
        cropped = tile.crop((sx1, sy1, sx2, sy2))
        base.paste(cropped.convert("RGB"), (x + sx1, y + sy1), cropped.getchannel("A"))

    def typeset(self, img, blocks, constrain=False):
        img = img.convert("RGB").copy()
        items = [None] * len(blocks)
        self.last_meta = []
        entries = []
        for index, block in enumerate(blocks):
            block_id = block.get("id", "")
            text = self.strip_quotes(str(block.get("tgt") or ""))
            if not text:
                items[index] = {"id": block_id, "status": "empty"}
                continue
            bbox = block.get("bbox") or {}
            x = float(bbox.get("x", 0) or 0)
            y = float(bbox.get("y", 0) or 0)
            w = float(bbox.get("w", 0) or 0)
            h = float(bbox.get("h", 0) or 0)
            angle = float(bbox.get("angle", 0) or 0)
            x = max(0.0, min(float(img.width - 1), x))
            y = max(0.0, min(float(img.height - 1), y))
            w = min(w, float(img.width) - x)
            h = min(h, float(img.height) - y)
            if w < 4.0 or h < 4.0:
                items[index] = {"id": block_id, "status": "failed"}
                continue
            entries.append({
                "index": index, "id": block_id, "text": text,
                "rect": (x, y, w, h), "angle": angle,
            })
        if not entries:
            return img, items
        try:
            if constrain:
                groups = [
                    {
                        "indices": [i],
                        "rect": entry["rect"],
                        "angle": entry["angle"],
                        "vertical": entry["rect"][3] > entry["rect"][2] * 1.15,
                    }
                    for i, entry in enumerate(entries)
                ]
            else:
                groups = build_groups(entries)
        except Exception as exc:
            for entry in entries:
                items[entry["index"]] = {"id": entry["id"], "status": "failed", "error": str(exc)}
            return img, items
        group_boxes = []
        for group in groups:
            group_boxes.append(tuple(float(v) for v in group["rect"]))
        gray = None
        for gi, group in enumerate(groups):
            members = [entries[i] for i in group["indices"]]
            ids = [m["id"] for m in members]
            joined = ""
            for member in members:
                piece = member["text"].strip()
                if not piece:
                    continue
                if joined and joined[-1].isascii() and joined[-1].isalnum() and piece[0].isascii() and piece[0].isalnum():
                    joined += " "
                joined += piece
            rect = group_boxes[gi]
            angle = float(group["angle"] or 0.0)
            try:
                if abs(angle) > 1.0:
                    spread = 0.0 if constrain else 0.08
                    base_rect = clamp_rect(expand_rect(rect, float(rect[2]) * spread, float(rect[3]) * spread), img.width, img.height)
                    patch_rect = base_rect
                    uw, uh = unrotate_dimensions(base_rect[2], base_rect[3], angle)
                    layout_rect = (
                        (base_rect[2] - uw) / 2.0,
                        (base_rect[3] - uh) / 2.0,
                        max(4.0, uw), max(4.0, uh),
                    )
                    safe_box = layout_rect
                    full_box = layout_rect
                    bg_luma = median_luma(img, base_rect)
                    vertical = uh > uw * 1.15
                elif constrain:
                    rx, ry, rw, rh = rect
                    patch_rect = (rx, ry, rw, rh)
                    inset = max(2.0, min(6.0, min(rw, rh) * 0.04))
                    safe_box = (
                        inset,
                        inset,
                        max(1.0, rw - 2.0 * inset),
                        max(1.0, rh - 2.0 * inset),
                    )
                    full_box = (0.0, 0.0, rw, rh)
                    bg_luma = median_luma(img, (rx, ry, rw, rh))
                    vertical = bool(group["vertical"])
                else:
                    if gray is None:
                        gray = gray_array(img)
                    obstacles = [b for bi, b in enumerate(group_boxes) if bi != gi]
                    info = estimate_bubble_region(img, rect, obstacles, gray=gray)
                    patch_rect = info["full"]
                    region = info["region"]
                    safe_box = (
                        float(region[0]) - float(patch_rect[0]),
                        float(region[1]) - float(patch_rect[1]),
                        float(region[2]), float(region[3]),
                    )
                    full_box = (0.0, 0.0, float(patch_rect[2]), float(patch_rect[3]))
                    bg_luma = float(info["bg_luma"])
                    vertical = bool(group["vertical"])
                if constrain:
                    patch_w = max(1, int(math.floor(float(patch_rect[2]))))
                    patch_h = max(1, int(math.floor(float(patch_rect[3]))))
                else:
                    patch_w = max(1, int(math.ceil(float(patch_rect[2]))))
                    patch_h = max(1, int(math.ceil(float(patch_rect[3]))))
                patch = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
                draw = ImageDraw.Draw(patch)
                fill, stroke = self._colors(bg_luma)
                if vertical:
                    overflow, meta = self._draw_vertical(patch, draw, joined, safe_box, full_box, fill, stroke)
                    layout_name = "vertical"
                else:
                    overflow, meta = self._draw_horizontal(patch, draw, joined, safe_box, full_box, fill, stroke)
                    layout_name = "horizontal"
                self._composite_patch(img, patch, patch_rect, angle, constrain)
                self.last_meta.append({
                    "ids": ids, "layout": layout_name, "overflow": bool(overflow),
                    "size": meta.get("size"), "stage": meta.get("stage"), "bg_luma": round(bg_luma, 1),
                })
                for member in members:
                    if overflow:
                        items[member["index"]] = {
                            "id": member["id"], "status": "failed", "error": "text overflow", "layout": layout_name,
                        }
                    else:
                        items[member["index"]] = {"id": member["id"], "status": "ok", "layout": layout_name}
            except Exception as exc:
                for member in members:
                    items[member["index"]] = {"id": member["id"], "status": "failed", "error": str(exc)}
        return img, items
