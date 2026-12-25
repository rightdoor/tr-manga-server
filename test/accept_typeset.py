"""Typesetting acceptance: OCR and translate test pictures, render via the stateless API, and compare with baseline."""
import argparse
import io
import json
import os
import sys
import time

import requests
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for _path in (ROOT, TOOLS):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from manga_server.config import load_config
from typeset_engine import Typesetter


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("MANGA_BASE", "http://127.0.0.1:8080"))
    pic_env = os.environ.get("MANGA_TEST_PIC", "")
    ap.add_argument("--pictures", default=os.path.dirname(os.path.abspath(pic_env)) if pic_env else os.path.join(ROOT, "test", "pictures"))
    ap.add_argument("--out", default=os.path.join(ROOT, "test", "output", "typeset_accept"))
    ap.add_argument("--baseline", default=os.path.join(ROOT, "test", "output", "typeset_baseline"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--profile", default="acgn-ja-zh")
    ap.add_argument("--model", default="hayai")
    return ap.parse_args()


def body(resp):
    try:
        return resp.json()
    except Exception:
        return {}


def list_pictures(directory):
    names = []
    for name in sorted(os.listdir(directory)):
        if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            names.append(name)
    return names


def upload(base, path, name):
    raw = open(path, "rb").read()
    resp = requests.post(base + "/v1/files", files={"file": (name, raw, "application/octet-stream")}, timeout=120)
    data = body(resp)
    if resp.status_code != 201:
        raise RuntimeError("upload failed %s: %s" % (name, data))
    return data["result"]


def ocr_page(base, file_id, model):
    resp = requests.post(base + "/v1/ocr", json={"file_id": file_id, "input_kind": "page", "model": model}, timeout=300)
    data = body(resp)
    if resp.status_code != 200:
        raise RuntimeError("ocr failed %s: %s" % (file_id, data))
    return data["result"], data.get("usage") or {}


def translate(base, segments, profile):
    units = {}
    for start in range(0, len(segments), 100):
        chunk = segments[start:start + 100]
        resp = requests.post(base + "/v1/translate", json={"segments": chunk, "profile": profile, "temperature": 0.3}, timeout=900)
        data = body(resp)
        if resp.status_code != 200:
            raise RuntimeError("translate failed: %s" % data)
        for unit in data["result"]["units"]:
            units[unit["id"]] = unit
    return units


def load_font(path, size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def make_compare(before_path, after_path, out_path, font_path, title):
    before = Image.open(before_path).convert("RGB")
    after = Image.open(after_path).convert("RGB")
    target_h = min(1100, max(before.height, after.height))
    scale = target_h / float(max(before.height, after.height))
    before = before.resize((max(1, int(before.width * scale)), max(1, int(before.height * scale))), Image.Resampling.LANCZOS)
    after = after.resize((max(1, int(after.width * scale)), max(1, int(after.height * scale))), Image.Resampling.LANCZOS)
    header = 44
    gap = 16
    canvas = Image.new("RGB", (before.width + after.width + gap * 3, max(before.height, after.height) + header + gap), (225, 225, 225))
    draw = ImageDraw.Draw(canvas)
    font = load_font(font_path, 22)
    draw.text((gap, 10), "改前（旧排版）", font=font, fill=(20, 20, 20))
    draw.text((gap * 2 + before.width, 10), "改后（新排版）", font=font, fill=(20, 20, 20))
    canvas.paste(before, (gap, header))
    canvas.paste(after, (gap * 2 + before.width, header))
    canvas.save(out_path)
    return canvas


def build_overview(paths, out_path):
    thumbs = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        h = 520
        w = max(1, int(img.width * h / float(img.height)))
        thumbs.append(img.resize((w, h), Image.Resampling.LANCZOS))
    if not thumbs:
        return
    gap = 12
    width = sum(t.width for t in thumbs) + gap * (len(thumbs) + 1)
    sheet = Image.new("RGB", (width, 520 + gap * 2), (225, 225, 225))
    x = gap
    for thumb in thumbs:
        sheet.paste(thumb, (x, gap))
        x += thumb.width + gap
    sheet.save(out_path)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = list_pictures(args.pictures)
    if not names:
        print("no pictures found")
        return 1
    started = time.time()
    pages = {}
    segments = []
    for name in names:
        stem = os.path.splitext(name)[0]
        rec = upload(args.base, os.path.join(args.pictures, name), name)
        ocr, ocr_usage = ocr_page(args.base, rec["file_id"], args.model)
        pages[name] = {"file_id": rec["file_id"], "mask": ocr.get("mask") or "", "blocks": ocr.get("blocks") or [], "ocr_usage": ocr_usage}
        for block in pages[name]["blocks"]:
            text = (block.get("text") or "").strip()
            if text:
                segments.append({"id": stem + "_" + block["id"], "text": text})
        print("%s OCR %d blocks" % (name, len(pages[name]["blocks"])), flush=True)
    units = translate(args.base, segments, args.profile)
    print("translated %d segments in %.1fs" % (len(units), time.time() - started), flush=True)

    cfg = load_config(args.config)
    font_path = cfg.paths.font_bold
    typesetter = Typesetter(font_path)
    metrics = {"pages": {}, "overall": {}}
    compare_paths = []
    for name in names:
        stem = os.path.splitext(name)[0]
        info = pages[name]
        translations = []
        for block in info["blocks"]:
            src = (block.get("text") or "").strip()
            if not src:
                continue
            unit = units.get(stem + "_" + block["id"], {})
            translations.append({"id": block["id"], "bbox": block["bbox"], "tgt": unit.get("tgt") or "", "src": src})
        payload = {"file_id": info["file_id"], "mode": "inpaint_and_typeset", "mask": info["mask"], "translations": translations}
        resp = requests.post(args.base + "/v1/render", json=payload, timeout=300)
        data = body(resp)
        if resp.status_code != 200:
            raise RuntimeError("render failed %s: %s" % (name, data))
        result = data["result"]
        rendered = requests.get(args.base + result["url"], timeout=120).content
        render_path = os.path.join(args.out, stem + "_render.png")
        open(render_path, "wb").write(rendered)
        erased = requests.get(args.base + result["erased_url"], timeout=120).content
        erased_path = os.path.join(args.out, stem + "_erased.png")
        open(erased_path, "wb").write(erased)
        erased_img = Image.open(io.BytesIO(erased)).convert("RGB")
        typesetter.typeset(erased_img, translations)
        sizes = {}
        layout_counts = {}
        for meta in typesetter.last_meta:
            layout_counts[meta["layout"]] = layout_counts.get(meta["layout"], 0) + 1
            for tid in meta["ids"]:
                sizes[tid] = meta["size"]
        items = result.get("items") or []
        failed = [it["id"] for it in items if it.get("status") == "failed"]
        font_values = [v for v in sizes.values() if isinstance(v, int)]
        usage = data.get("usage") or {}
        metrics["pages"][name] = {
            "status": result.get("status"),
            "total": len(translations),
            "failed": failed,
            "font_sizes": sizes,
            "avg_font": round(sum(font_values) / len(font_values), 2) if font_values else 0,
            "min_font": min(font_values) if font_values else 0,
            "max_font": max(font_values) if font_values else 0,
            "layout_counts": layout_counts,
            "typeset_ms": usage.get("typeset_ms"),
            "items": items,
            "translations": translations,
        }
        before_path = os.path.join(args.baseline, stem + "_render.png")
        if os.path.isfile(before_path):
            compare_path = os.path.join(args.out, "compare_" + stem + ".png")
            compare = make_compare(before_path, render_path, compare_path, font_path, name)
            compare_paths.append(compare_path)
        print("%s rendered: failed %d/%d avg_font %.1f typeset_ms %s" % (
            name, len(failed), len(translations), metrics["pages"][name]["avg_font"], metrics["pages"][name]["typeset_ms"]), flush=True)

    all_items = [metrics["pages"][n] for n in names]
    all_fonts = [v for page in all_items for v in page["font_sizes"].values() if isinstance(v, int)]
    metrics["overall"] = {
        "pages": len(names),
        "total": sum(page["total"] for page in all_items),
        "failed": sum(len(page["failed"]) for page in all_items),
        "avg_font": round(sum(all_fonts) / len(all_fonts), 2) if all_fonts else 0,
        "min_font": min(all_fonts) if all_fonts else 0,
        "max_font": max(all_fonts) if all_fonts else 0,
        "typeset_ms_total": sum(int(page.get("typeset_ms") or 0) for page in all_items),
    }
    if compare_paths:
        build_overview(compare_paths, os.path.join(args.out, "compare_all.png"))

    baseline_renders = os.path.join(args.baseline, "renders.json")
    status = 0
    if os.path.isfile(baseline_renders):
        base_renders = json.load(open(baseline_renders, encoding="utf-8"))
        base_failed = sum(1 for info in base_renders.values() for it in info.get("items", []) if it.get("status") == "failed")
        base_total = sum(len(info.get("translations", [])) for info in base_renders.values())
        base_metrics_path = os.path.join(args.baseline, "metrics.json")
        base_avg = None
        base_min = None
        if os.path.isfile(base_metrics_path):
            base_overall = json.load(open(base_metrics_path, encoding="utf-8")).get("overall") or {}
            base_avg = base_overall.get("avg_font")
            base_min = base_overall.get("min_font")
        metrics["baseline"] = {"failed": base_failed, "total": base_total, "avg_font": base_avg, "min_font": base_min}
        checks = [
            ("failed not worse", metrics["overall"]["failed"] <= base_failed),
            ("all segments rendered", metrics["overall"]["failed"] == 0 and metrics["overall"]["total"] >= base_total),
            ("min font >= 10", metrics["overall"]["min_font"] >= 10),
        ]
        if metrics["overall"]["total"] != base_total:
            print("segments changed by OCR block splitting: %d -> %d" % (base_total, metrics["overall"]["total"]))
        if base_avg is not None:
            checks.append(("avg font >= baseline", metrics["overall"]["avg_font"] >= base_avg))
        if base_min is not None:
            checks.append(("min font >= baseline", metrics["overall"]["min_font"] >= base_min))
        print("baseline: failed %d/%d avg_font %s min_font %s" % (base_failed, base_total, base_avg, base_min))
        print("new: pages %d total %d failed %d avg_font %.2f min_font %d max_font %d typeset_ms %d" % (
            names and metrics["overall"]["pages"], metrics["overall"]["total"], metrics["overall"]["failed"],
            metrics["overall"]["avg_font"], metrics["overall"]["min_font"], metrics["overall"]["max_font"],
            metrics["overall"]["typeset_ms_total"]))
        for label, ok in checks:
            print(("PASS " if ok else "FAIL ") + label)
            if not ok:
                status = 1
    else:
        print("new: pages %d total %d failed %d avg_font %.2f min_font %d max_font %d" % (
            metrics["overall"]["pages"], metrics["overall"]["total"], metrics["overall"]["failed"],
            metrics["overall"]["avg_font"], metrics["overall"]["min_font"], metrics["overall"]["max_font"]))
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("output:", args.out, "elapsed %.1fs" % (time.time() - started))
    return status


if __name__ == "__main__":
    sys.exit(main())
