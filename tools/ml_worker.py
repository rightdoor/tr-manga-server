# ML worker providing OCR, inpainting, and typesetting over a JSON-line protocol.
import argparse
import ctypes
import gc
import json
import math
import os
import sys
import time

if os.name == "nt":
    for _dll_dir in os.environ.get("MANGA_SERVER_DLL_DIRS", "").split(os.pathsep):
        if _dll_dir and os.path.isdir(_dll_dir) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(_dll_dir)
            except Exception:
                pass

PROTO_OUT = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hayai_onnx_infer import HayaiONNXPipeline
from box_split import split_box_rect
from text_mask import clip_mask_to_blocks
from typeset_engine import Typesetter

import torch
import torch.nn as nn


def ok_response(payload=None):
    data = {"ok": True}
    if payload:
        data.update(payload)
    return data


def err_response(message):
    return {"ok": False, "error": str(message)}


class TextDetector:
    GPU_PROVIDERS = (
        ("cuda", "CUDAExecutionProvider"),
        ("rocm", "ROCMExecutionProvider"),
        ("dml", "DmlExecutionProvider"),
    )

    def __init__(self, model_path, threads=8, device="auto"):
        self.model_path = model_path
        self.threads = int(threads)
        self.device = str(device or "auto").strip().lower()
        self.session = None

    def get_session(self):
        if self.session is not None:
            return self.session
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        available = list(ort.get_available_providers())
        requested = dict(self.GPU_PROVIDERS)
        if self.device == "cpu":
            attempts = [["CPUExecutionProvider"]]
        elif self.device in requested:
            provider = requested[self.device]
            if provider not in available:
                raise RuntimeError("%s is not available" % provider)
            attempts = [[provider, "CPUExecutionProvider"]]
        else:
            attempts = []
            for _name, provider in self.GPU_PROVIDERS:
                if provider in available:
                    attempts.append([provider, "CPUExecutionProvider"])
            attempts.append(["CPUExecutionProvider"])
        last_error = None
        for providers in attempts:
            try:
                self.session = ort.InferenceSession(self.model_path, opts, providers=providers)
                return self.session
            except Exception as exc:
                last_error = exc
                self.session = None
                if self.device != "auto":
                    raise
        if last_error is not None:
            raise last_error
        raise RuntimeError("no ONNX Runtime execution provider available")

    def detect(self, img, conf_thresh=0.4, nms_thresh=0.35):
        img = img.convert("RGB")
        w, h = img.size
        scale = min(1024.0 / w, 1024.0 / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (1024, 1024), (114, 114, 114))
        canvas.paste(resized, (0, 0))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)[None]
        blk, seg, _ = self.get_session().run(None, {"images": arr})
        blk = blk[0]
        obj = blk[:, 4]
        cls0 = blk[:, 5]
        cls1 = blk[:, 6]
        cls = np.maximum(cls0, cls1)
        scores = obj * cls
        keep = scores > conf_thresh
        idx = np.where(keep)[0]
        sx = w / float(nw)
        sy = h / float(nh)
        boxes = []
        for i in idx:
            cx, cy, bw, bh = [float(v) for v in blk[i, :4]]
            x1 = (cx - bw / 2.0) * sx
            y1 = (cy - bh / 2.0) * sy
            x2 = (cx + bw / 2.0) * sx
            y2 = (cy + bh / 2.0) * sy
            x1 = max(0.0, min(w, x1))
            y1 = max(0.0, min(h, y1))
            x2 = max(0.0, min(w, x2))
            y2 = max(0.0, min(h, y2))
            if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                continue
            boxes.append([x1, y1, x2, y2, float(scores[i])])
        boxes.sort(key=lambda b: b[4], reverse=True)
        kept = []
        for b in boxes:
            drop = False
            for k in kept:
                if axis_iou(b, k) > nms_thresh:
                    drop = True
                    break
            if not drop:
                kept.append(b)
            if len(kept) >= 300:
                break
        kept.sort(key=lambda b: (b[0], b[1]))
        result = []
        for i, b in enumerate(kept):
            result.append({
                "id": "b%d" % i,
                "bbox": {"x": b[0], "y": b[1], "w": b[2] - b[0], "h": b[3] - b[1], "angle": 0.0},
                "confidence": b[4],
            })
        mask_arr = seg[0, 0, :nh, :nw]
        mask_arr = np.clip(mask_arr, 0.0, 1.0)
        mask_img = Image.fromarray((mask_arr * 255).astype(np.uint8), mode="L")
        if (nw, nh) != (w, h):
            mask_img = mask_img.resize((w, h), Image.Resampling.BILINEAR)
        mask_arr = (np.asarray(mask_img) > 76).astype(np.uint8) * 255
        mask_img = Image.fromarray(mask_arr, mode="L")
        return result, mask_img


def axis_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


class FourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, fft_norm="ortho"):
        super().__init__()
        self.groups = groups
        self.fft_norm = fft_norm
        self.conv_layer = nn.Conv2d(in_channels * 2, out_channels * 2, 1, 1, 0, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        batch = x.shape[0]
        ffted = torch.fft.rfftn(x, dim=(-2, -1), norm=self.fft_norm)
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view((batch, -1) + ffted.size()[3:])
        ffted = self.conv_layer(ffted)
        ffted = self.relu(self.bn(ffted))
        ffted = ffted.view((batch, -1, 2) + ffted.size()[2:]).permute(0, 1, 3, 4, 2).contiguous()
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        return torch.fft.irfftn(ffted, s=x.shape[-2:], dim=(-2, -1), norm=self.fft_norm)


class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, groups=1, enable_lfu=False):
        super().__init__()
        self.enable_lfu = enable_lfu
        self.downsample = nn.AvgPool2d(kernel_size=(2, 2), stride=2) if stride == 2 else nn.Identity()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(out_channels // 2, out_channels // 2, groups)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, 1, groups=groups, bias=False)

    def forward(self, x):
        x = self.downsample(x)
        x = self.conv1(x)
        output = self.fu(x)
        return self.conv2(x + output)


class FFC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, ratio_gin, ratio_gout, stride=1, padding=0,
                 dilation=1, groups=1, bias=False, enable_lfu=False):
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout
        self.global_in_num = in_cg
        conv = lambda i, o: nn.Conv2d(i, o, kernel_size, stride, padding, dilation, groups, bias, padding_mode="reflect") if i > 0 and o > 0 else nn.Identity()
        self.convl2l = conv(in_cl, out_cl)
        self.convl2g = conv(in_cl, out_cg)
        self.convg2l = conv(in_cg, out_cl)
        self.convg2g = SpectralTransform(in_cg, out_cg, stride, 1 if groups == 1 else groups // 2, enable_lfu) if in_cg > 0 and out_cg > 0 else nn.Identity()

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_xl, out_xg = 0, 0
        if self.ratio_gout != 1:
            out_xl = self.convl2l(x_l) + self.convg2l(x_g)
        if self.ratio_gout != 0:
            out_xg = self.convl2g(x_l) + self.convg2g(x_g)
        return out_xl, out_xg


class FFC_BN_ACT(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, ratio_gin, ratio_gout, stride=1, padding=0,
                 dilation=1, groups=1, bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU,
                 enable_lfu=False):
        super().__init__()
        self.ratio_gout = ratio_gout
        self.ffc = FFC(in_channels, out_channels, kernel_size, ratio_gin, ratio_gout, stride, padding, dilation,
                       groups, bias, enable_lfu)
        global_channels = int(out_channels * ratio_gout)
        self.bn_l = norm_layer(out_channels - global_channels) if ratio_gout != 1 else nn.Identity()
        self.bn_g = norm_layer(global_channels) if ratio_gout != 0 else nn.Identity()
        self.act_l = activation_layer(inplace=True) if ratio_gout != 1 else nn.Identity()
        self.act_g = activation_layer(inplace=True) if ratio_gout != 0 else nn.Identity()

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        x_l = self.act_l(self.bn_l(x_l))
        x_g = self.act_g(self.bn_g(x_g))
        return x_l, x_g


class FFCResnetBlock(nn.Module):
    def __init__(self, dim, ratio_gin=0.75, ratio_gout=0.75, dilation=1, norm_layer=nn.BatchNorm2d,
                 activation_layer=nn.ReLU):
        super().__init__()
        self.conv1 = FFC_BN_ACT(dim, dim, 3, ratio_gin, ratio_gout, stride=1, padding=dilation,
                                dilation=dilation, norm_layer=norm_layer, activation_layer=activation_layer)
        self.conv2 = FFC_BN_ACT(dim, dim, 3, ratio_gin, ratio_gout, stride=1, padding=dilation,
                                dilation=dilation, norm_layer=norm_layer, activation_layer=activation_layer)

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        id_l, id_g = x_l, x_g
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))
        out_l = id_l + x_l
        out_g = id_g + x_g if isinstance(x_g, torch.Tensor) else 0
        return out_l, out_g


class ConcatTupleLayer(nn.Module):
    def forward(self, x):
        x_l, x_g = x
        if isinstance(x_g, torch.Tensor):
            return torch.cat([x_l, x_g], dim=1)
        return x_l


class FFCResNetGenerator(nn.Module):
    def __init__(self, input_nc=4, output_nc=3, ngf=64, n_downsampling=3, n_blocks=18, ratio_g=0.75):
        super().__init__()
        model = [nn.ReflectionPad2d(3)]
        model += [FFC_BN_ACT(input_nc, ngf, 7, 0, 0, stride=1, padding=0)]
        model += [FFC_BN_ACT(ngf, ngf * 2, 3, 0, 0, stride=2, padding=1)]
        model += [FFC_BN_ACT(ngf * 2, ngf * 4, 3, 0, 0, stride=2, padding=1)]
        model += [FFC_BN_ACT(ngf * 4, ngf * 8, 3, 0, ratio_g, stride=2, padding=1)]
        for _ in range(n_blocks):
            model += [FFCResnetBlock(ngf * 8, ratio_g, ratio_g)]
        model += [ConcatTupleLayer()]
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [
                nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(int(ngf * mult / 2)),
                nn.ReLU(inplace=True),
            ]
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        cur = (self.model[0](x), 0)
        cur = self.model[1]((cur[0], 0))
        for layer in list(self.model)[2:]:
            cur = layer(cur)
        return torch.sigmoid(cur)


def otsu_threshold(gray):
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0
    max_between = -1.0
    threshold = 127
    for i in range(256):
        w_b += int(hist[i])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * int(hist[i])
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > max_between:
            max_between = between
            threshold = i
    return threshold


def _label_runs(binary):
    h, w = binary.shape
    parent = []
    runs = []
    prev_runs = []
    for y in range(h):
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
                q += 1
            if label is None:
                label = len(parent)
                parent.append(label)
            current.append((x1, x2, label))
            runs.append((x1, x2, y, label))
        prev_runs = current
    return parent, runs


def _component_filter(binary):
    h, w = binary.shape
    parent, runs = _label_runs(binary)
    if not runs:
        return np.zeros((h, w), dtype=np.uint8)
    roots = [0] * len(parent)
    for i in range(len(parent)):
        r = i
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        roots[i] = r
    max_area = max(64, int(h * w * 0.25))
    stats = {}
    for x1, x2, y, label in runs:
        root = roots[label]
        area = x2 - x1
        entry = stats.get(root)
        if entry is None:
            touch = y == 0 or y == h - 1 or x1 == 0 or x2 == w
            stats[root] = [area, x1, x2 - 1, y, y, touch]
        else:
            entry[0] += area
            if x1 < entry[1]:
                entry[1] = x1
            if x2 - 1 > entry[2]:
                entry[2] = x2 - 1
            if y > entry[4]:
                entry[4] = y
            if (y == 0 or y == h - 1 or x1 == 0 or x2 == w):
                entry[5] = True
    accepted = set()
    for root, entry in stats.items():
        area, minx, maxx, miny, maxy, touch = entry
        if area < 2 or area > max_area:
            continue
        cw = maxx - minx + 1
        ch = maxy - miny + 1
        if touch and (cw > w * 0.6 or ch > h * 0.6):
            continue
        if touch and area > 400 and cw > w * 0.5:
            continue
        accepted.add(root)
    if not accepted:
        return np.zeros((h, w), dtype=np.uint8)
    keep = np.zeros((h, w), dtype=np.uint8)
    for x1, x2, y, label in runs:
        if roots[label] in accepted:
            keep[y, x1:x2] = 255
    return keep


def auto_text_mask(img):
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    gray = (arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114)
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    th = otsu_threshold(gray_u8)
    if np.median(gray_u8) < 110:
        dark = gray_u8 > max(th, 80)
    else:
        dark = gray_u8 < th
    h, w = dark.shape
    keep = _component_filter(dark)
    mask = Image.fromarray(keep, mode="L")
    if keep.max() == 0:
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        draw.rectangle([max(0, int(w * 0.08)), max(0, int(h * 0.08)), max(1, int(w * 0.92)), max(1, int(h * 92 / 100))], fill=255)
    mask = mask.filter(ImageFilter.MaxFilter(5))
    return mask


class Inpainter:
    def __init__(self, weights_path, max_side=1280, threads=8):
        from safetensors.torch import load_file
        state = load_file(weights_path)
        self.net = FFCResNetGenerator()
        self.net.load_state_dict(state)
        self.net.eval()
        self.max_side = int(max_side)
        torch.set_num_threads(max(1, min(int(threads or 8), os.cpu_count() or 4)))

    def _inpaint_crop(self, work_img, work_mask, x0, y0, x1, y1):
        crop = np.asarray(work_img.crop((x0, y0, x1, y1)))
        crop_mask = np.asarray(work_mask.crop((x0, y0, x1, y1)))
        ch, cw = crop.shape[:2]
        pw = (8 - cw % 8) % 8
        ph = (8 - ch % 8) % 8
        pad_mode = "reflect" if ph < ch and pw < cw and ch > 1 and cw > 1 else "edge"
        arr_p = np.pad(crop, ((0, ph), (0, pw), (0, 0)), mode=pad_mode)
        m_p = np.pad(crop_mask, ((0, ph), (0, pw)), mode=pad_mode)
        x = torch.from_numpy(arr_p).permute(2, 0, 1)[None].float() / 255.0
        mt = (torch.from_numpy(m_p)[None, None].float() / 255.0 > 0.5).float()
        with torch.inference_mode():
            pred = self.net(torch.cat([x * (1.0 - mt), mt], dim=1))
        pred = pred[0, :, :ch, :cw].permute(1, 2, 0).detach().cpu().numpy()
        pred = np.clip(pred, 0.0, 1.0)
        base = crop.astype(np.float32) / 255.0
        mask_f = crop_mask > 127
        composed = base.copy()
        composed[mask_f] = pred[mask_f]
        return Image.fromarray((composed * 255.0).astype(np.uint8), mode="RGB")

    def _roi_boxes(self, mask_img, width, height):
        gap = max(8, int(round(min(width, height) * 0.012)))
        grown = mask_img.filter(ImageFilter.MaxFilter(2 * gap + 1))
        grown_bool = np.asarray(grown) > 127
        parent, runs = _label_runs(grown_bool)
        if not runs:
            return None
        margin = max(24, int(round(min(width, height) * 0.04)))
        bounds = {}
        for x1, x2, y, label in runs:
            root = label
            while parent[root] != root:
                parent[root] = parent[parent[root]]
                root = parent[root]
            entry = bounds.get(root)
            if entry is None:
                bounds[root] = [x1, x2 - 1, y, y]
            else:
                if x1 < entry[0]:
                    entry[0] = x1
                if x2 - 1 > entry[1]:
                    entry[1] = x2 - 1
                if y > entry[3]:
                    entry[3] = y
        boxes = []
        for entry in bounds.values():
            boxes.append((max(0, entry[0] - margin), max(0, entry[2] - margin),
                          min(width, entry[1] + 1 + margin), min(height, entry[3] + 1 + margin)))
        boxes.sort()
        merged = []
        for box in boxes:
            for i, other in enumerate(merged):
                if not (box[2] < other[0] or other[2] < box[0] or box[3] < other[1] or other[3] < box[1]):
                    merged[i] = (min(box[0], other[0]), min(box[1], other[1]),
                                 max(box[2], other[2]), max(box[3], other[3]))
                    break
            else:
                merged.append(box)
        return merged

    def inpaint(self, img, mask):
        img = img.convert("RGB")
        orig_w, orig_h = img.size
        out_w, out_h = orig_w, orig_h
        work_img = img
        work_mask = mask.convert("L")
        if max(orig_w, orig_h) > self.max_side:
            scale = self.max_side / float(max(orig_w, orig_h))
            out_w = max(8, int(round(orig_w * scale)))
            out_h = max(8, int(round(orig_h * scale)))
            work_img = img.resize((out_w, out_h), Image.Resampling.LANCZOS)
            work_mask = work_mask.resize((out_w, out_h), Image.Resampling.NEAREST)
        arr = np.asarray(work_img)
        m = np.asarray(work_mask)
        mask_f = m > 127
        if not mask_f.any():
            return img.copy()
        boxes = self._roi_boxes(work_mask, out_w, out_h)
        if boxes and len(boxes) <= 64 and sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) <= 0.75 * out_w * out_h:
            work = work_img.copy()
            for x0, y0, x1, y1 in boxes:
                sub_mask = np.zeros_like(mask_f)
                sub_mask[y0:y1, x0:x1] = mask_f[y0:y1, x0:x1]
                if not sub_mask.any():
                    continue
                sub_img = Image.fromarray(sub_mask.astype(np.uint8) * 255, mode="L")
                patch = self._inpaint_crop(work, sub_img, x0, y0, x1, y1)
                work.paste(patch, (x0, y0))
            result = work
        else:
            result = self._inpaint_crop(work_img, work_mask, 0, 0, out_w, out_h)
        if (out_w, out_h) != (orig_w, orig_h):
            scaled = result.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
            original = np.asarray(img, dtype=np.uint8).copy()
            full_mask = np.asarray(mask.convert("L").resize((orig_w, orig_h), Image.Resampling.NEAREST)) > 127
            original[full_mask] = np.asarray(scaled, dtype=np.uint8)[full_mask]
            result = Image.fromarray(original, mode="RGB")
        return result


class Worker:
    def __init__(self, args):
        self.args = args
        self.detector = None
        self.hayai = None
        self.inpainter = None
        self.typesetter = None
        self.threads = int(args.threads)

    def get_detector(self):
        if self.detector is None:
            self.detector = TextDetector(self.args.detector, self.threads, device=self.args.ort_device)
        return self.detector

    def get_hayai(self):
        if self.hayai is None:
            self.hayai = HayaiONNXPipeline(self.args.hayai_dir, precision="fp32", providers=["CPUExecutionProvider"], num_threads=self.threads)
        return self.hayai

    def get_inpainter(self):
        if self.inpainter is None:
            self.inpainter = Inpainter(self.args.lama, max_side=self.args.lama_max_side, threads=self.threads)
        return self.inpainter

    def get_typesetter(self):
        if self.typesetter is None:
            self.typesetter = Typesetter(self.args.font)
        return self.typesetter

    def loaded_state(self):
        return {
            "detector": self.detector is not None,
            "hayai": self.hayai is not None,
            "lama": self.inpainter is not None,
        }

    def unload(self, req):
        targets = req.get("models")
        if targets is None:
            single = req.get("model")
            targets = [single] if single else ["all"]
        if isinstance(targets, str):
            targets = [targets]
        aliases = {
            "detector": "detector",
            "comic-text-detector": "detector",
            "hayai": "hayai",
            "hayai-ocr": "hayai",
            "lama": "lama",
            "lama-manga": "lama",
        }
        wanted = []
        for target in targets:
            key = str(target).strip().lower()
            if key == "all":
                wanted = ["detector", "hayai", "lama"]
                break
            canonical = aliases.get(key)
            if canonical and canonical not in wanted:
                wanted.append(canonical)
        attrs = {"detector": "detector", "hayai": "hayai", "lama": "inpainter"}
        unloaded = []
        already = []
        for canonical in wanted:
            attr = attrs[canonical]
            if getattr(self, attr) is not None:
                setattr(self, attr, None)
                unloaded.append(canonical)
            else:
                already.append(canonical)
        gc.collect()
        if os.name == "posix" and sys.platform.startswith("linux"):
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
        return ok_response({
            "unloaded": unloaded,
            "already_unloaded": already,
            "loaded": self.loaded_state(),
        })

    def _detect_blocks(self, req, save_crops=True):
        image_path = req["image"]
        out_dir = req.get("out_dir") or os.path.join(os.path.dirname(image_path), "_crops")
        os.makedirs(out_dir, exist_ok=True)
        img = Image.open(image_path).convert("RGB")
        t0 = time.time()
        boxes, mask = self.get_detector().detect(img, float(req.get("conf_thresh", 0.4)), float(req.get("nms_thresh", 0.35)))
        mask_bool = np.asarray(mask) > 127
        split_boxes = []
        for box in boxes:
            bb = box["bbox"]
            for part in split_box_rect(mask_bool, (bb["x"], bb["y"], bb["w"], bb["h"])):
                item = dict(box)
                item["bbox"] = {"x": float(part[0]), "y": float(part[1]), "w": float(part[2]), "h": float(part[3])}
                split_boxes.append(item)
        boxes = split_boxes
        mask = clip_mask_to_blocks(mask, boxes)
        detect_ms = int((time.time() - t0) * 1000)
        mask_path = os.path.join(out_dir, "mask.png")
        mask.save(mask_path)
        blocks = []
        crops = []
        for i, b in enumerate(boxes):
            bb = b["bbox"]
            pad = 4
            x1 = max(0, int(math.floor(bb["x"])) - pad)
            y1 = max(0, int(math.floor(bb["y"])) - pad)
            x2 = min(img.width, int(math.ceil(bb["x"] + bb["w"])) + pad)
            y2 = min(img.height, int(math.ceil(bb["y"] + bb["h"])) + pad)
            if x2 <= x1 or y2 <= y1:
                x1 = max(0, int(bb["x"]))
                y1 = max(0, int(bb["y"]))
                x2 = min(img.width, max(x1 + 1, int(bb["x"] + bb["w"])))
                y2 = min(img.height, max(y1 + 1, int(bb["y"] + bb["h"])))
            crop = img.crop((x1, y1, x2, y2))
            crop_path = os.path.join(out_dir, "crop_%d.png" % i) if save_crops else ""
            if save_crops:
                crop.save(crop_path)
            crops.append(crop)
            blocks.append({
                "id": "b%d" % i,
                "bbox": bb,
                "confidence": b["confidence"],
                "order": i,
                "crop": crop_path,
                "text": "",
                "status": "empty",
                "model": "hayai",
            })
        return img, blocks, crops, mask_path, detect_ms

    def detect(self, req):
        started = time.time()
        img, blocks, _, mask_path, detect_ms = self._detect_blocks(req)
        return ok_response({
            "width": img.width,
            "height": img.height,
            "mask": mask_path,
            "blocks": blocks,
            "usage": {"detect_ms": detect_ms, "total_ms": int((time.time() - started) * 1000), "blocks": len(blocks)},
        })

    def ocr_page(self, req):
        started = time.time()
        img, blocks, crops, mask_path, detect_ms = self._detect_blocks(req, save_crops=False)
        texts = []
        if crops:
            t1 = time.time()
            texts = self.get_hayai().ocr(crops, max_patches="auto", batch_size=16)
            if isinstance(texts, str):
                texts = [texts]
        else:
            t1 = time.time()
        ocr_ms = int((time.time() - t1) * 1000)
        for i, b in enumerate(blocks):
            text = (texts[i] if i < len(texts) else "").strip()
            b["text"] = text
            if not text:
                b["status"] = "empty"
            elif b["confidence"] < 0.5:
                b["status"] = "low_confidence"
            else:
                b["status"] = "ok"
        return ok_response({
            "width": img.width,
            "height": img.height,
            "mask": mask_path,
            "blocks": blocks,
            "usage": {"detect_ms": detect_ms, "ocr_ms": ocr_ms, "total_ms": int((time.time() - started) * 1000), "blocks": len(blocks)},
        })

    def ocr_crop(self, req):
        image_path = req["image"]
        out_dir = req.get("out_dir") or os.path.dirname(image_path)
        os.makedirs(out_dir, exist_ok=True)
        started = time.time()
        img = Image.open(image_path).convert("RGB")
        crop_path = ""
        t0 = time.time()
        max_patches = req.get("max_patches", "auto")
        if max_patches != "auto":
            max_patches = max(1, min(int(max_patches), 1024))
        max_new_tokens = max(1, min(int(req.get("max_new_tokens", 128)), 512))
        text = self.get_hayai().ocr(img, max_patches=max_patches, max_new_tokens=max_new_tokens)
        if isinstance(text, list):
            text = text[0] if text else ""
        text = (text or "").strip()
        status = "ok" if text else "empty"
        block = {
            "id": "b0",
            "bbox": {"x": 0.0, "y": 0.0, "w": float(img.width), "h": float(img.height), "angle": 0.0},
            "confidence": 1.0,
            "order": 0,
            "crop": crop_path,
            "text": text,
            "status": status,
            "model": "hayai",
        }
        return ok_response({
            "width": img.width,
            "height": img.height,
            "mask": "",
            "blocks": [block],
            "usage": {"ocr_ms": int((time.time() - t0) * 1000), "total_ms": int((time.time() - started) * 1000), "blocks": 1},
        })

    def render(self, req):
        started = time.time()
        image_path = req["image"]
        out_dir = req.get("out_dir") or os.path.dirname(image_path)
        os.makedirs(out_dir, exist_ok=True)
        mode = req.get("mode", "inpaint_and_typeset")
        constrain = bool(req.get("constrain"))
        img = Image.open(image_path).convert("RGB")
        if mode == "typeset_only":
            # Typeset the translation straight onto the original page: no
            # inpainting, no mask work.
            t1 = time.time()
            blocks = req.get("blocks") or []
            canvas, items = self.get_typesetter().typeset(img, blocks, constrain=constrain)
            final_path = os.path.join(out_dir, "render.png")
            canvas.save(final_path)
            render_ms = int((time.time() - t1) * 1000)
            return ok_response({
                "width": img.width,
                "height": img.height,
                "mask": "",
                "erased": "",
                "rendered": final_path,
                "items": items,
                "usage": {"inpaint_ms": 0, "typeset_ms": render_ms, "total_ms": int((time.time() - started) * 1000)},
            })
        mask_path = req.get("mask_path") or ""
        mask_img = None
        if mask_path:
            if not os.path.isfile(mask_path):
                raise ValueError("mask not accessible")
            try:
                m = Image.open(mask_path)
                m.load()
            except Exception as exc:
                raise ValueError(f"invalid mask image: {exc}")
            if m.mode not in ("L", "1"):
                raise ValueError("mask must be a single-channel grayscale image")
            m = m.convert("L")
            if m.size != img.size:
                raise ValueError("mask size mismatch")
            if np.asarray(m).max() == 0:
                mask_img = None
            else:
                mask_img = m
        if mask_img is None:
            mask_img = auto_text_mask(img)
        mask_out = os.path.join(out_dir, "inpaint_mask.png")
        mask_img.save(mask_out)
        t0 = time.time()
        inpainted = self.get_inpainter().inpaint(img, mask_img)
        inpaint_ms = int((time.time() - t0) * 1000)
        erased_path = os.path.join(out_dir, "inpaint.png")
        inpainted.save(erased_path)
        final_path = erased_path
        items = []
        render_ms = 0
        if mode == "inpaint_and_typeset":
            t1 = time.time()
            blocks = req.get("blocks") or []
            canvas, items = self.get_typesetter().typeset(inpainted, blocks, constrain=constrain)
            final_path = os.path.join(out_dir, "render.png")
            canvas.save(final_path)
            render_ms = int((time.time() - t1) * 1000)
        else:
            items = [{"id": b.get("id", ""), "status": "inpainted"} for b in (req.get("blocks") or [])]
        return ok_response({
            "width": img.width,
            "height": img.height,
            "mask": mask_out,
            "erased": erased_path,
            "rendered": final_path,
            "items": items,
            "usage": {"inpaint_ms": inpaint_ms, "typeset_ms": render_ms, "total_ms": int((time.time() - started) * 1000)},
        })

    def dispatch(self, req):
        cmd = req.get("cmd")
        if cmd == "ping":
            return ok_response({
                "service": "ml-worker",
                "loaded": self.loaded_state(),
                "models": {
                    "detector": os.path.isfile(self.args.detector),
                    "hayai": os.path.isdir(self.args.hayai_dir) and os.path.isfile(os.path.join(self.args.hayai_dir, "tokenizer.json")),
                    "lama": os.path.isfile(self.args.lama),
                    "font": os.path.isfile(self.args.font),
                    "font_regular": os.path.isfile(self.args.font_regular),
                },
                "ort_device": self.args.ort_device,
                "ort_providers": list(ort.get_available_providers()),
            })
        if cmd == "unload":
            return self.unload(req)
        if cmd == "detect":
            return self.detect(req)
        if cmd == "ocr_page":
            return self.ocr_page(req)
        if cmd == "ocr_crop":
            return self.ocr_crop(req)
        if cmd == "render":
            return self.render(req)
        if cmd == "warmup":
            self.get_detector()
            self.get_hayai()
            self.get_inpainter()
            return ok_response({"warmed": True})
        return err_response("unknown command: %s" % cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--detector", default="")
    ap.add_argument("--hayai-dir", default="")
    ap.add_argument("--lama", default="")
    ap.add_argument("--font", default="")
    ap.add_argument("--font-regular", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lama-max-side", type=int, default=1280)
    ap.add_argument("--ort-device", default="auto", choices=("auto", "cpu", "cuda", "rocm", "dml"))
    args = ap.parse_args()
    if not args.detector:
        args.detector = os.path.join(args.models_dir, "comic-text-detector", "comic-text-detector.onnx")
    if not args.hayai_dir:
        args.hayai_dir = os.path.join(args.models_dir, "hayai-ocr")
    if not args.lama:
        args.lama = os.path.join(args.models_dir, "lama-manga", "lama-manga.safetensors")
    worker = Worker(args)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = worker.dispatch(req)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            resp = err_response(exc)
        resp["loaded"] = worker.loaded_state()
        PROTO_OUT.write(json.dumps(resp, ensure_ascii=False) + "\n")
        PROTO_OUT.flush()


if __name__ == "__main__":
    main()
