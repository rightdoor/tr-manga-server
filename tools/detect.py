#!/usr/bin/env python3
# Standalone pure-Python comic-text-detector runner producing boxes, crops, and a text mask.
import argparse
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


def load_session(model_path, threads=8):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    if "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            return ort.InferenceSession(model_path, opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        except Exception:
            pass
    return ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "detect_out"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "comic-text-detector", "comic-text-detector.onnx"))
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--nms", type=float, default=0.35)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    img = Image.open(args.image).convert("RGB")
    w, h = img.size
    scale = min(1024.0 / w, 1024.0 / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (1024, 1024), (114, 114, 114))
    canvas.paste(resized, (0, 0))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    providers = ["CPUExecutionProvider"] if args.cpu else None
    if providers is not None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(args.model, opts, providers=providers)
    else:
        sess = load_session(args.model, args.threads)
    blk, seg, _ = sess.run(None, {"images": arr})
    blk = blk[0]
    scores = blk[:, 4] * np.maximum(blk[:, 5], blk[:, 6])
    idx = np.where(scores > args.conf)[0]
    sx, sy = w / float(nw), h / float(nh)
    boxes = []
    for i in idx:
        cx, cy, bw, bh = [float(v) for v in blk[i, :4]]
        x1 = max(0.0, min(w, (cx - bw / 2.0) * sx))
        y1 = max(0.0, min(h, (cy - bh / 2.0) * sy))
        x2 = max(0.0, min(w, (cx + bw / 2.0) * sx))
        y2 = max(0.0, min(h, (cy + bh / 2.0) * sy))
        if x2 - x1 < 2.0 or y2 - y1 < 2.0:
            continue
        boxes.append([x1, y1, x2, y2, float(scores[i])])
    boxes.sort(key=lambda b: b[4], reverse=True)
    kept = []
    for b in boxes:
        if all(axis_iou(b, k) <= args.nms for k in kept):
            kept.append(b)
        if len(kept) >= 300:
            break
    kept.sort(key=lambda b: (b[0], b[1]))
    blocks = []
    for i, b in enumerate(kept):
        pad = 4
        x1 = max(0, int(b[0]) - pad)
        y1 = max(0, int(b[1]) - pad)
        x2 = min(w, int(b[2]) + pad)
        y2 = min(h, int(b[3]) + pad)
        crop_path = os.path.join(args.out, "crop_%d.png" % i)
        img.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))).save(crop_path)
        blocks.append({
            "id": "b%d" % i,
            "bbox": {"x": b[0], "y": b[1], "w": b[2] - b[0], "h": b[3] - b[1], "angle": 0.0},
            "confidence": b[4],
            "crop": crop_path,
        })
    mask_arr = np.clip(seg[0, 0, :nh, :nw], 0.0, 1.0)
    mask_img = Image.fromarray((mask_arr * 255).astype(np.uint8), mode="L")
    if (nw, nh) != (w, h):
        mask_img = mask_img.resize((w, h), Image.Resampling.BILINEAR)
    mask_arr = (np.asarray(mask_img) > 76).astype(np.uint8) * 255
    mask_path = os.path.join(args.out, "mask.png")
    Image.fromarray(mask_arr, mode="L").save(mask_path)
    print(json.dumps({"image": args.image, "width": w, "height": h, "mask": mask_path, "blocks": blocks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
