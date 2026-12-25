"""API acceptance tests against a running manga-server (docs/API.md)."""
import io
import os
import sys
import tempfile

import requests
from PIL import Image

BASE = os.environ.get("MANGA_BASE", "http://127.0.0.1:8080")
HERE = os.path.dirname(os.path.abspath(__file__))
PIC = os.environ.get("MANGA_TEST_PIC") or os.path.join(HERE, "pictures", "01.jpeg")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)[:400]) if detail else ""), flush=True)


def body(resp):
    try:
        return resp.json()
    except Exception:
        return {}


def no_session_id(payload):
    return "session_id" not in str(payload)


def main():
    if not os.path.isfile(PIC):
        print("SKIP: test picture not found: %s (set MANGA_TEST_PIC or add test/pictures/01.jpeg)" % PIC, flush=True)
        return 0
    with open(PIC, "rb") as fh:
        pic_bytes = fh.read()
    pic = Image.open(io.BytesIO(pic_bytes)).convert("RGB")

    r = requests.get(BASE + "/healthz", timeout=10)
    h = body(r)
    check("healthz", r.status_code == 200 and h.get("status") == "ok" and "models" in h and no_session_id(h), h.get("status"))

    r = requests.get(BASE + "/v1/capabilities", timeout=10)
    c = body(r).get("result") or {}
    check("capabilities", r.status_code == 200 and "hayai" in (c.get("ocr_models") or [])
          and c.get("input_kinds") == ["page", "crop"] and no_session_id(c), c.get("ocr_models"))
    check("capabilities file_ttl_seconds", isinstance(c.get("file_ttl_seconds"), int)
          and c.get("file_ttl_seconds") >= 0, c.get("file_ttl_seconds"))
    check("capabilities render_modes", c.get("render_modes") == ["inpaint_only", "inpaint_and_typeset", "typeset_only"],
          c.get("render_modes"))

    r = requests.post(BASE + "/v1/files", files={"file": ("01.jpeg", pic_bytes, "image/jpeg")}, timeout=30)
    up = body(r).get("result") or {}
    file_id = up.get("file_id", "")
    check("files upload", r.status_code == 201 and file_id.startswith("file_"), up.get("filename"))

    r = requests.get(BASE + "/v1/files/" + file_id, timeout=30)
    check("files download", r.status_code == 200 and r.content == pic_bytes
          and r.headers.get("content-type", "").startswith("image/"), len(r.content))

    r = requests.get(BASE + "/v1/files/" + file_id + "?download=1", timeout=30)
    check("files download=1", r.status_code == 200 and "attachment" in r.headers.get("content-disposition", ""),
          r.headers.get("content-disposition"))

    r = requests.post(BASE + "/v1/files", files={"file": ("日本語のファイル.png", pic_bytes, "image/png")}, timeout=30)
    unicode_id = (body(r).get("result") or {}).get("file_id", "")
    r = requests.get(BASE + "/v1/files/" + unicode_id + "?download=1", timeout=30)
    check("files unicode filename download", r.status_code == 200 and "attachment" in r.headers.get("content-disposition", "")
          and r.content == pic_bytes, r.headers.get("content-disposition"))

    r = requests.post(BASE + "/v1/ocr", files={"file": ("01.jpeg", pic_bytes, "image/jpeg")},
                      data={"input_kind": "page", "model": "hayai"}, timeout=180)
    ocr = body(r).get("result") or {}
    blocks = ocr.get("blocks") or []
    ok_block = bool(blocks) and all({"id", "page", "bbox", "text", "confidence", "order", "status", "model"} <= set(b) for b in blocks)
    ok_block = ok_block and all("crop" not in b for b in blocks) and all({"x", "y", "w", "h"} <= set(b["bbox"]) for b in blocks)
    check("ocr page blocks", r.status_code == 200 and ocr.get("model") == "hayai" and ok_block and no_session_id(ocr),
          "blocks=%d" % len(blocks))
    upper = [b for b in blocks if "ジェルマ" in (b.get("text") or "")]
    lower = [b for b in blocks if "変身" in (b.get("text") or "")]
    split_ok = (len(blocks) == 10 and len({b["id"] for b in blocks}) == 10 and len(upper) == 1 and len(lower) == 1
                and upper[0]["id"] != lower[0]["id"]
                and upper[0]["bbox"]["y"] + upper[0]["bbox"]["h"] <= lower[0]["bbox"]["y"])
    check("ocr page splits spaced blocks", split_ok,
          (len(blocks), upper[0]["bbox"] if upper else None, lower[0]["bbox"] if lower else None))
    mask_url = ocr.get("mask") or ""
    check("ocr page mask url", mask_url.startswith("/v1/files/"), mask_url)
    if mask_url:
        rm = requests.get(BASE + mask_url, timeout=30)
        mask_img = None
        try:
            mask_img = Image.open(io.BytesIO(rm.content))
        except Exception:
            pass
        check("ocr page mask downloadable", rm.status_code == 200 and mask_img is not None
              and mask_img.size == pic.size, mask_img.size if mask_img else rm.status_code)

    crop_img = pic.crop((40, 60, 240, 200))
    buf = io.BytesIO()
    crop_img.save(buf, format="PNG")
    r = requests.post(BASE + "/v1/files", files={"file": ("crop.png", buf.getvalue(), "image/png")}, timeout=30)
    crop_id = (body(r).get("result") or {}).get("file_id", "")
    r = requests.post(BASE + "/v1/ocr", json={"file_id": crop_id, "input_kind": "crop"}, timeout=180)
    ocr_crop = body(r).get("result") or {}
    cb = (ocr_crop.get("blocks") or [])
    check("ocr crop single block", r.status_code == 200 and len(cb) == 1 and cb[0]["id"] == "b0"
          and cb[0]["bbox"]["w"] == float(crop_img.width) and cb[0]["bbox"]["h"] == float(crop_img.height)
          and ocr_crop.get("mask") == "", cb[0]["bbox"] if cb else ocr_crop)

    r = requests.post(BASE + "/v1/translate", json={
        "segments": [{"id": "a", "text": "こんにちは"}, {"id": "b", "text": "起電 光剣"}],
        "profile": "acgn-ja-zh",
    }, timeout=600)
    tr = body(r).get("result") or {}
    units = tr.get("units") or []
    check("translate units", r.status_code == 200 and tr.get("model") == "murasaki-4b"
          and len(units) == 2 and all(u.get("tgt") for u in units) and no_session_id(tr),
          [u.get("tgt") for u in units] or body(r))

    mask_img = Image.new("L", pic.size, 0)
    for x in range(120, 320):
        for y in range(100, 300):
            mask_img.putpixel((x, y), 255)
    mbuf = io.BytesIO()
    mask_img.save(mbuf, format="PNG")
    r = requests.post(BASE + "/v1/files", files={"file": ("mask.png", mbuf.getvalue(), "image/png")}, timeout=30)
    mask_id = (body(r).get("result") or {}).get("file_id", "")
    check("mask upload", r.status_code == 201 and bool(mask_id), mask_id)

    r = requests.post(BASE + "/v1/render", json={
        "file_id": file_id, "mode": "inpaint_only", "mask": "/v1/files/" + mask_id, "translations": [],
    }, timeout=300)
    rr = body(r).get("result") or {}
    url = rr.get("url") or ""
    check("render inpaint_only empty translations", r.status_code == 200 and url.startswith("/v1/files/")
          and rr.get("mode") == "inpaint_only" and no_session_id(rr), rr.get("status"))
    if url:
        rd = requests.get(BASE + url, timeout=60)
        out = Image.open(io.BytesIO(rd.content)).convert("RGB")
        same_outside = True
        changed_inside = 0
        for x in range(0, pic.width, 7):
            for y in range(0, pic.height, 7):
                inside = 120 <= x < 320 and 100 <= y < 300
                if inside:
                    if out.getpixel((x, y)) != pic.getpixel((x, y)):
                        changed_inside += 1
                elif out.getpixel((x, y)) != pic.getpixel((x, y)):
                    same_outside = False
                    break
            if not same_outside:
                break
        check("render only mask region changed", rd.status_code == 200 and same_outside and changed_inside > 0,
              "changed_inside=%d same_outside=%s" % (changed_inside, same_outside))

    r = requests.post(BASE + "/v1/render", json={
        "file_id": file_id, "mode": "inpaint_and_typeset", "mask": "/v1/files/" + mask_id,
        "translations": [{"id": "t0", "bbox": {"x": 120, "y": 100, "w": 200, "h": 200}, "tgt": "测试文本"}],
    }, timeout=300)
    rr2 = body(r).get("result") or {}
    url2 = rr2.get("url") or ""
    check("render typeset", r.status_code == 200 and url2.startswith("/v1/files/") and rr2.get("items")
          and requests.get(BASE + url2, timeout=60).status_code == 200, rr2.get("status"))

    r = requests.post(BASE + "/v1/render", json={
        "file_id": file_id, "mode": "inpaint_and_typeset", "mask": "/v1/files/" + mask_id,
        "translations": [{"id": "t_angle", "bbox": {"x": 100, "y": 80, "w": 220, "h": 160, "angle": 12}, "tgt": "倾斜排版测试"}],
    }, timeout=300)
    rr3 = body(r).get("result") or {}
    it3 = (rr3.get("items") or [{}])[0]
    check("render typeset angled", r.status_code == 200 and rr3.get("url") and it3.get("status") == "ok"
          and it3.get("layout") == "horizontal", it3)

    r = requests.post(BASE + "/v1/render", json={
        "file_id": file_id, "mode": "inpaint_and_typeset", "mask": "/v1/files/" + mask_id,
        "translations": [{"id": "t_nan", "bbox": {"x": "nan", "y": 100, "w": 200, "h": 200}, "tgt": "测试文本"}],
    }, timeout=30)
    check("render bbox nan -> 422", r.status_code == 422
          and (body(r).get("error") or {}).get("code") == "validation_error", body(r).get("error"))

    r = requests.post(BASE + "/v1/render", json={
        "file_id": file_id, "mode": "inpaint_and_typeset", "mask": "/v1/files/" + mask_id,
        "translations": [{"id": "t_inf", "bbox": {"x": 100, "y": 80, "w": 220, "h": 160, "angle": "inf"}, "tgt": "测试文本"}],
    }, timeout=30)
    check("render angle inf -> 422", r.status_code == 422
          and (body(r).get("error") or {}).get("code") == "validation_error", body(r).get("error"))

    small_buf = io.BytesIO()
    Image.new("RGB", (120, 80), "white").save(small_buf, format="PNG")
    r = requests.post(BASE + "/v1/files", files={"file": ("small.png", small_buf.getvalue(), "image/png")}, timeout=30)
    small_id = (body(r).get("result") or {}).get("file_id", "")

    def render_small(mask_value):
        return requests.post(BASE + "/v1/render", json={
            "file_id": small_id, "mode": "inpaint_only", "mask": mask_value, "translations": [],
        }, timeout=60)

    mismatched = io.BytesIO()
    Image.new("L", (60, 40), 255).save(mismatched, format="PNG")
    r = requests.post(BASE + "/v1/files", files={"file": ("mask_small.png", mismatched.getvalue(), "image/png")}, timeout=30)
    mismatched_id = (body(r).get("result") or {}).get("file_id", "")
    r = render_small("/v1/files/" + mismatched_id)
    check("render mask size mismatch -> 422", r.status_code == 422
          and (body(r).get("error") or {}).get("message") == "mask size mismatch", body(r).get("error"))

    rgb_mask = io.BytesIO()
    Image.new("RGB", (120, 80), "white").save(rgb_mask, format="PNG")
    r = requests.post(BASE + "/v1/files", files={"file": ("mask_rgb.png", rgb_mask.getvalue(), "image/png")}, timeout=30)
    rgb_mask_id = (body(r).get("result") or {}).get("file_id", "")
    r = render_small("/v1/files/" + rgb_mask_id)
    check("render rgb mask -> 422", r.status_code == 422
          and (body(r).get("error") or {}).get("message") == "mask must be a single-channel grayscale image",
          body(r).get("error"))

    broken_mask = os.path.join(tempfile.gettempdir(), "manga_broken_mask.png")
    with open(broken_mask, "wb") as fh:
        fh.write(b"not image")
    r = render_small(broken_mask)
    check("render broken mask -> 422", r.status_code == 422
          and (body(r).get("error") or {}).get("message") == "invalid mask image", body(r).get("error"))

    small_jpeg = io.BytesIO()
    Image.new("RGB", (120, 80), (180, 120, 60)).save(small_jpeg, format="JPEG")
    r = requests.post(BASE + "/v1/files", files={"file": ("small.jpg", small_jpeg.getvalue(), "image/jpeg")}, timeout=30)
    jpeg_id = (body(r).get("result") or {}).get("file_id", "")
    r = requests.post(BASE + "/v1/render", json={
        "file_id": jpeg_id, "mode": "inpaint_only", "translations": [],
        "output_format": "original", "quality": 60,
    }, timeout=120)
    rr4 = body(r).get("result") or {}
    url4 = rr4.get("url") or ""
    d4 = requests.get(BASE + url4, timeout=60) if url4 else None
    jpeg_out = Image.open(io.BytesIO(d4.content)) if d4 is not None else None
    check("render original format jpeg", r.status_code == 200 and d4 is not None
          and d4.headers.get("content-type", "").startswith("image/jpeg")
          and jpeg_out is not None and jpeg_out.format == "JPEG", d4.headers.get("content-type") if d4 else body(r))

    if rr4.get("mask_url"):
        dm = requests.get(BASE + rr4["mask_url"], timeout=60)
        mask_im = Image.open(io.BytesIO(dm.content))
        check("render mask stays grayscale png", dm.status_code == 200
              and dm.headers.get("content-type", "").startswith("image/png")
              and mask_im.format == "PNG" and mask_im.mode == "L", (dm.headers.get("content-type"), mask_im.mode))

    r = requests.post(BASE + "/v1/render", json={
        "file_id": small_id, "mode": "inpaint_only", "translations": [],
        "output_format": "webp", "quality": 40,
    }, timeout=120)
    rr5 = body(r).get("result") or {}
    url5 = rr5.get("url") or ""
    d5 = requests.get(BASE + url5, timeout=60) if url5 else None
    webp_out = Image.open(io.BytesIO(d5.content)) if d5 is not None else None
    check("render webp quality", r.status_code == 200 and d5 is not None
          and d5.headers.get("content-type", "").startswith("image/webp")
          and webp_out is not None and webp_out.format == "WEBP", d5.headers.get("content-type") if d5 else body(r))

    bad_options = [
        {"output_format": "tiff"}, {"output_format": 123},
        {"quality": 0}, {"quality": 96}, {"quality": True}, {"quality": "80"},
    ]
    bad_results = []
    for opts in bad_options:
        payload = {"file_id": small_id, "mode": "inpaint_only", "translations": []}
        payload.update(opts)
        r = requests.post(BASE + "/v1/render", json=payload, timeout=30)
        if r.status_code != 422 or (body(r).get("error") or {}).get("code") != "validation_error":
            bad_results.append((opts, r.status_code, body(r).get("error")))
    check("render bad output options -> 422", not bad_results, bad_results)

    r = requests.post(BASE + "/v1/models/unload", json={"model": "all"}, timeout=120)
    ur = body(r).get("result") or {}
    check("models unload", r.status_code == 200 and ur.get("model") == "all" and isinstance(ur.get("models"), dict),
          (ur.get("unloaded"), ur.get("busy")))

    legacy = [
        ("GET", "/v1/sessions", None), ("POST", "/v1/sessions", {}),
        ("GET", "/v1/sessions/sess_x", None), ("DELETE", "/v1/sessions/sess_x", None),
        ("POST", "/v1/sessions/sess_x/ocr", {}), ("GET", "/v1/sessions/sess_x/ocr", None),
        ("PUT", "/v1/sessions/sess_x/ocr", {}), ("POST", "/v1/sessions/sess_x/translate", {}),
        ("GET", "/v1/sessions/sess_x/translation", None), ("PUT", "/v1/sessions/sess_x/translation", {}),
        ("POST", "/v1/sessions/sess_x/render", {}), ("GET", "/v1/sessions/sess_x/render", None),
        ("POST", "/v1/sessions/sess_x/commit", {}), ("GET", "/v1/sessions/sess_x/events", None),
        ("POST", "/v1/sessions/sess_x/ocr/b0/retry", {}), ("POST", "/v1/sessions/sess_x/translate/b0/retry", {}),
    ]
    bad = []
    for method, path, payload in legacy:
        r = requests.request(method, BASE + path, json=payload, timeout=30)
        err = body(r).get("error") or {}
        if r.status_code != 404 or err.get("code") != "not_found":
            bad.append((method, path, r.status_code))
    check("sessions removed -> 404", not bad, bad)

    failed = [name for name, ok in RESULTS if not ok]
    print("\n%d checks, %d failed" % (len(RESULTS), len(failed)), flush=True)
    if failed:
        print("FAILED: " + ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
