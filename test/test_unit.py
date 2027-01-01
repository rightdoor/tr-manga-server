"""Unit tests for pure helpers, config defaults, envelopes, file-store TTL, box splitting, and typesetting."""
import os
import queue
import random
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for _path in (ROOT, TOOLS):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from PIL import Image, ImageDraw  # noqa: E402

import manga_server  # noqa: E402
from manga_server.app import App, _download_disposition, _is_within  # noqa: E402
from manga_server.config import default_config, load_config  # noqa: E402
from manga_server.domain import apply_reading_order, bbox_obj, summarize_translation_status  # noqa: E402
from manga_server.hardware import check_llama_version, validate_explicit_profile  # noqa: E402
from manga_server.http_base import (  # noqa: E402
    FileResponse, Request, RequestError, decode_path, error_envelope, extract_ocr_options, ok_envelope, parse_multipart,
)
from manga_server.http_transport import MangaRequestHandler  # noqa: E402
from manga_server.ml_client import MLWorker, WorkerBusyError  # noqa: E402
from manga_server.models_manifest import resolve_entries, tree_lines  # noqa: E402
from manga_server.ocr_api import OCRMixin, normalize_bbox, normalize_ocr_model  # noqa: E402
from manga_server.render_api import encode_output, parse_output_options, validate_mask  # noqa: E402
from manga_server.storage import Store  # noqa: E402
from manga_server.translate_api import _context_text, _temperature  # noqa: E402
from manga_server.translator import available_ocr_models, available_profiles  # noqa: E402
from box_split import split_box_rect  # noqa: E402
from hayai_onnx_infer import HayaiONNXPipeline  # noqa: E402
from text_mask import clip_mask_to_blocks  # noqa: E402
from typeset_engine import Typesetter  # noqa: E402
from typeset_layout import (  # noqa: E402
    VerticalShaper, balanced_wrap, boxes_should_merge, build_groups, estimate_bubble_region, gray_array, kinsoku_ok,
    unrotate_dimensions, vertical_columns_for_size, vertical_token_height, vertical_tokens,
)


class TestDomain(unittest.TestCase):
    def test_bbox_angle(self):
        self.assertNotIn("angle", bbox_obj(1, 2, 3, 4))
        self.assertEqual(bbox_obj(1, 2, 3, 4, 5)["angle"], 5.0)

    def test_bbox_rejects_non_finite(self):
        values = [
            ("nan", 0, 0, 0, 0),
            (0, "inf", 0, 0, 0),
            (0, 0, 0, "1e999", 0),
            (0, 0, 0, 0, float("inf")),
            (True, 0, 0, 0, 0),
            (None, 0, 0, 0, 0),
        ]
        for value in values:
            with self.assertRaises(ValueError):
                bbox_obj(*value)

    def test_reading_order_columns_right_to_left(self):
        blocks = [
            {"id": "left", "bbox": {"x": 10, "y": 0, "w": 20, "h": 20}},
            {"id": "right_top", "bbox": {"x": 100, "y": 0, "w": 20, "h": 20}},
            {"id": "right_bottom", "bbox": {"x": 100, "y": 50, "w": 20, "h": 20}},
        ]
        out = apply_reading_order(blocks, 200)
        self.assertEqual([b["id"] for b in out], ["right_top", "right_bottom", "left"])
        self.assertEqual([b["order"] for b in out], [0, 1, 2])
        self.assertEqual(apply_reading_order([], 100), [])

    def test_translation_status(self):
        self.assertEqual(summarize_translation_status([]), "empty")
        self.assertEqual(summarize_translation_status([{"status": "ok"}]), "ok")
        self.assertEqual(summarize_translation_status([{"status": "ok"}, {"status": "failed"}]), "partial")
        self.assertEqual(summarize_translation_status([{"status": "failed"}]), "failed")
        self.assertEqual(summarize_translation_status([{"status": "empty"}]), "empty")


class TestEnvelopes(unittest.TestCase):
    def test_ok_envelope_has_no_session_id(self):
        env = ok_envelope("req_x", {"a": 1}, {"total_ms": 5})
        self.assertEqual(env, {"request_id": "req_x", "status": "ok", "result": {"a": 1}, "usage": {"total_ms": 5}})
        self.assertNotIn("session_id", env)

    def test_error_envelope(self):
        env = error_envelope("req_y", "bad_request", "oops")
        self.assertEqual(env["status"], "failed")
        self.assertEqual(env["error"], {"code": "bad_request", "message": "oops"})
        self.assertNotIn("session_id", env)

    def test_decode_path(self):
        self.assertEqual(decode_path("/v1/files/file_1%20x?q=1"), "/v1/files/file_1 x")


class TestOcrHelpers(unittest.TestCase):
    def test_normalize_ocr_model(self):
        for value in ("", "auto", "hayai", "hayai-ocr", "hayai-ocr-v2.7", None):
            self.assertEqual(normalize_ocr_model(value), "hayai")
        for value in ("paddle", "paddleocr", "paddleocr-vl", "paddleocr-vl-manga", "paddleocr-vl-for-manga", "Paddle"):
            self.assertEqual(normalize_ocr_model(value), "paddleocr-vl-manga")
        with self.assertRaises(ValueError):
            normalize_ocr_model("unknown-model")
        with self.assertRaises(ValueError):
            normalize_ocr_model(123)

    def test_normalize_bbox(self):
        self.assertEqual(normalize_bbox(None), {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0})
        self.assertEqual(normalize_bbox({"x": 1, "y": 2, "w": 3, "h": 4}), {"x": 1.0, "y": 2.0, "w": 3.0, "h": 4.0})
        with self.assertRaises(ValueError):
            normalize_bbox({"x": "abc"})

    def test_normalize_bbox_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            normalize_bbox({"x": "nan"})
        with self.assertRaises(ValueError):
            normalize_bbox({"angle": "inf"})

    def test_extract_ocr_options(self):
        self.assertEqual(extract_ocr_options(None), {})
        self.assertEqual(
            extract_ocr_options({"conf_thresh": 0.5, "max_patches": "auto", "max_new_tokens": 64, "ignored": 1}),
            {"conf_thresh": 0.5, "max_patches": "auto", "max_new_tokens": 64},
        )
        with self.assertRaises(ValueError):
            extract_ocr_options([])
        with self.assertRaises(ValueError):
            extract_ocr_options({"conf_thresh": 2})
        with self.assertRaises(ValueError):
            extract_ocr_options({"max_patches": 1.5})

    def test_number_option_overflow(self):
        for key in ("conf_thresh", "max_patches", "max_new_tokens"):
            with self.assertRaises(ValueError):
                extract_ocr_options({key: 10 ** 400})

    def test_temperature_overflow(self):
        with self.assertRaises(RequestError) as ctx:
            _temperature(10 ** 400)
        self.assertEqual(ctx.exception.status, 422)

    def test_parse_multipart(self):
        body = (
            b"--BOUND\r\nContent-Disposition: form-data; name=\"input_kind\"\r\n\r\npage\r\n"
            b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n"
            b"Content-Type: image/png\r\n\r\nPNGDATA\r\n--BOUND--\r\n"
        )
        fields, files = parse_multipart("multipart/form-data; boundary=BOUND", body)
        self.assertEqual(fields, {"input_kind": "page"})
        self.assertEqual(files["file"], ("a.png", b"PNGDATA"))


    def test_parse_multipart_no_copy(self):
        data = b"x" * (1 << 20)
        body = (
            b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n"
            b"Content-Type: image/png\r\n\r\n" + data + b"\r\n--BOUND--\r\n"
        )
        _, files = parse_multipart("multipart/form-data; boundary=BOUND", body)
        self.assertIsInstance(files["file"][1], memoryview)
        self.assertEqual(files["file"][1].tobytes(), data)


class TestConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = default_config(ROOT)
        self.assertEqual(cfg.runtime.vram_profile, "8+")
        self.assertEqual(cfg.runtime.file_ttl_seconds, 3600)
        self.assertTrue(cfg.models.paddleocr_model.endswith("PaddleOCR-VL-manga-Q4_K_M.gguf"))
        self.assertTrue(cfg.models.paddleocr_mmproj.endswith("mmproj-Q8_0.gguf"))
        self.assertEqual(cfg.models.paddleocr_vram_mib, 800)
        self.assertEqual(cfg.server.max_connections, 64)
        self.assertEqual(cfg.limits.max_large_bodies, 2)
        self.assertEqual(cfg.limits.large_body_threshold_mb, 8)

    def test_example_config_loads(self):
        cfg = load_config(os.path.join(ROOT, "config.example.yaml"))
        self.assertEqual(cfg.runtime.vram_profile, "8+")
        self.assertGreater(cfg.limits.max_upload_mb, 0)

    def test_linux_config_loads(self):
        cfg = load_config(os.path.join(ROOT, "config.linux.yaml"))
        self.assertEqual(cfg.runtime.ort_device, "auto")

    def test_only_8plus_profile(self):
        self.assertEqual(validate_explicit_profile("8+"), "8+")
        with self.assertRaises(ValueError):
            validate_explicit_profile("4-8")

    def test_llama_version_not_restricted(self):
        self.assertFalse(hasattr(default_config(ROOT).runtime, "llama_commit"))
        fake_proc = SimpleNamespace(returncode=0, stdout="version: 9123 (deadbeefcafe)", stderr="")
        with mock.patch("manga_server.hardware.os.path.isfile", return_value=True), \
                mock.patch("manga_server.hardware.subprocess.run", return_value=fake_proc):
            result = check_llama_version("/fake/llama-server")
        self.assertTrue(result["ok"])
        self.assertIn("deadbeefcafe", result["output"])

    def test_serve_does_not_check_llama_version(self):
        from manga_server import cli
        with mock.patch.object(cli, "load_config", return_value=SimpleNamespace()), \
                mock.patch.object(cli, "check_llama_version", side_effect=AssertionError("unexpected version check")), \
                mock.patch.object(cli, "serve", return_value=0) as serve_mock:
            self.assertEqual(cli.main(["serve", "--config", "config.yaml"]), 0)
        serve_mock.assert_called_once()

    def test_config_rejects_removed_profile(self):
        for value in ("4-8", "auto"):
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "config.yaml")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("runtime:\n  vram_profile: %s\n" % value)
                with self.assertRaises(ValueError):
                    load_config(path)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "config.yaml")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("runtime:\n  vram_profile: 8+\n")
            self.assertEqual(load_config(path).runtime.vram_profile, "8+")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "config.yaml")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{}\n")
            self.assertEqual(load_config(path).runtime.vram_profile, "8+")

    def test_font_discovery_prefers_fonts_dir(self):
        from manga_server.config import _default_fonts
        with tempfile.TemporaryDirectory() as project, tempfile.TemporaryDirectory() as base:
            fonts = os.path.join(base, "fonts")
            os.makedirs(fonts)
            for name in ("b.ttf", "a.otf", "notes.txt"):
                with open(os.path.join(fonts, name), "wb") as fh:
                    fh.write(b"x")
            bold, regular = _default_fonts(project, base)
            self.assertTrue(bold.endswith(os.path.join("fonts", "a.otf")))
            self.assertTrue(regular.endswith(os.path.join("fonts", "a.otf")))


class TestStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "data")
        self.files = os.path.join(self.base, "files")
        os.makedirs(self.files, exist_ok=True)
        self.store = Store(self.base)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _file(self, fid, path, created_at="2026-12-21T10:00:00.000000Z"):
        self.store.save_file({
            "file_id": fid, "filename": os.path.basename(path), "path": path, "size": 1,
            "sha256": "", "width": 1, "height": 1, "created_at": created_at,
        })

    def test_save_get_list_delete(self):
        path = os.path.join(self.files, "a.png")
        with open(path, "wb") as fh:
            fh.write(b"x")
        self._file("file_a", path)
        self.assertEqual(self.store.get_file("file_a")["path"], path)
        self.assertEqual(len(self.store.list_files()), 1)
        self.store.delete_file("file_a")
        self.assertIsNone(self.store.get_file("file_a"))
        self.assertEqual(self.store.list_files(), [])

    def test_expired_files_uses_index(self):
        old = os.path.join(self.files, "indexed-old.png")
        new = os.path.join(self.files, "indexed-new.png")
        self._file("file_indexed_old", old, "2000-01-01T00:00:00.000000Z")
        self._file("file_indexed_new", new, "2999-01-01T00:00:00.000000Z")
        self.assertEqual([rec["file_id"] for rec in self.store.expired_files(3600)], ["file_indexed_old"])

    def test_expired_files(self):
        old = os.path.join(self.files, "old.png")
        new = os.path.join(self.files, "new.png")
        with open(old, "wb") as fh:
            fh.write(b"x")
        with open(new, "wb") as fh:
            fh.write(b"x")
        self._file("file_old", old, "2000-01-01T00:00:00.000000Z")
        self._file("file_new", new, "2999-01-01T00:00:00.000000Z")
        expired = self.store.expired_files(3600)
        self.assertEqual([r["file_id"] for r in expired], ["file_old"])
        self.assertEqual(self.store.expired_files(0), [])

    def test_cleanup_legacy(self):
        legacy_dir = os.path.join(self.files, "sessions", "sess_1", "crops")
        os.makedirs(legacy_dir, exist_ok=True)
        legacy_file = os.path.join(legacy_dir, "crop.png")
        with open(legacy_file, "wb") as fh:
            fh.write(b"x")
        keep = os.path.join(self.files, "keep.png")
        with open(keep, "wb") as fh:
            fh.write(b"x")
        self._file("file_legacy", legacy_file)
        self._file("file_keep", keep)
        removed = self.store.cleanup_legacy(self.files)
        self.assertEqual(removed, 1)
        self.assertIsNone(self.store.get_file("file_legacy"))
        self.assertIsNotNone(self.store.get_file("file_keep"))
        self.assertFalse(os.path.isdir(os.path.join(self.files, "sessions")))


class TestDownloadDisposition(unittest.TestCase):
    def test_download_disposition(self):
        value = _download_disposition("日本語のファイル.png")
        value.encode("ascii")
        self.assertIn('filename="download.png"', value)
        self.assertIn("filename*=UTF-8''%E6%97%A5", value)
        unsafe = _download_disposition('a"b\r\n.png')
        self.assertEqual(unsafe.count('"'), 2)
        self.assertNotIn("\r", unsafe)
        self.assertNotIn("\n", unsafe)


class TestFileLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = self.tmp.name
        cfg = default_config(base)
        cfg.paths.files = os.path.join(base, "files")
        cfg.paths.data = os.path.join(base, "data")
        self.store = Store(cfg.paths.data)
        stop = threading.Event()
        stop.set()
        self.app = App(cfg, self.store, None, None, stop)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _old_record(self, fid, path):
        self.store.save_file({
            "file_id": fid,
            "filename": os.path.basename(path),
            "path": path,
            "size": os.path.getsize(path),
            "sha256": "",
            "width": 1,
            "height": 1,
            "created_at": "2000-01-01T00:00:00.000000Z",
        })

    def test_cleanup_keeps_external_file(self):
        outside = os.path.join(self.tmp.name, "outside.png")
        Image.new("RGB", (1, 1), "white").save(outside)
        self._old_record("file_outside", outside)
        self.app._cleanup_expired_files()
        self.assertTrue(os.path.isfile(outside))
        self.assertIsNone(self.store.get_file("file_outside"))

    def test_cleanup_removes_managed_file_and_dirs(self):
        directory = os.path.join(self.app.cfg.paths.files, "uploads", "x")
        os.makedirs(directory)
        path = os.path.join(directory, "image.png")
        Image.new("RGB", (1, 1), "white").save(path)
        self._old_record("file_managed", path)
        self.app._cleanup_expired_files()
        self.assertFalse(os.path.exists(path))
        self.assertFalse(os.path.isdir(directory))
        self.assertFalse(os.path.isdir(os.path.dirname(directory)))
        self.assertIsNone(self.store.get_file("file_managed"))

    def test_cleanup_sibling_prefix_not_managed(self):
        outside = os.path.join(self.app.cfg.paths.files + "2", "image.png")
        os.makedirs(os.path.dirname(outside))
        Image.new("RGB", (1, 1), "white").save(outside)
        self._old_record("file_sibling", outside)
        self.app._cleanup_expired_files()
        self.assertTrue(os.path.isfile(outside))
        self.assertIsNone(self.store.get_file("file_sibling"))

    def test_handle_file_get_returns_handle(self):
        path = os.path.join(self.app.cfg.paths.files, "a.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.new("RGB", (8, 8), "white").save(path)
        self._old_record("file_x", path)
        req = Request(method="GET", path="/v1/files/file_x", raw_query="", headers={}, body=b"")
        resp = self.app.handle_file_get(req, "/v1/files/file_x")
        self.assertIsInstance(resp, FileResponse)
        self.assertIsNotNone(resp.fh)
        with open(path, "rb") as expected:
            self.assertEqual(resp.fh.read(), expected.read())
        resp.fh.close()

    def test_import_local_file_copies(self):
        src = os.path.join(self.tmp.name, "source.png")
        Image.new("RGB", (8, 8), "white").save(src)
        rec = self.app.import_local_file(src)
        self.assertTrue(_is_within(rec["path"], self.app.cfg.paths.files))
        self.assertTrue(os.path.isfile(rec["path"]))
        with open(src, "rb") as original, open(rec["path"], "rb") as copied:
            self.assertEqual(copied.read(), original.read())
        rec["created_at"] = "2000-01-01T00:00:00.000000Z"
        self.store.save_file(rec)
        self.app._cleanup_expired_files()
        self.assertTrue(os.path.isfile(src))
        self.assertFalse(os.path.exists(rec["path"]))
        self.assertIsNone(self.store.get_file(rec["file_id"]))


class TestMLWorker(unittest.TestCase):
    def test_ml_worker_busy_timeout(self):
        worker = MLWorker(default_config(ROOT))
        result = []
        started = threading.Event()

        def call():
            started.set()
            begin = time.monotonic()
            try:
                worker.call({"cmd": "ping"}, timeout=0.2)
            except Exception as exc:
                result.append((exc, time.monotonic() - begin))

        worker._lock.acquire()
        thread = threading.Thread(target=call)
        thread.start()
        started.wait(1.0)
        thread.join(2.0)
        worker._lock.release()
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0][0], WorkerBusyError)
        self.assertLess(result[0][1], 1.0)

    def test_ml_worker_no_replay(self):
        class FakeStream:
            def __init__(self):
                self.writes = 0

            def write(self, data):
                self.writes += 1
                return len(data)

            def close(self):
                pass

        class FakeProc:
            def __init__(self):
                self.stdin = FakeStream()
                self.stdout = FakeStream()
                self.stderr = FakeStream()

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        for response in (b"{bad json", None):
            worker = MLWorker(default_config(ROOT))
            proc = FakeProc()
            worker._start_locked = lambda: None
            worker._proc = proc
            worker._lines = queue.Queue()
            worker._lines.put(response)
            with self.assertRaises(RuntimeError):
                worker.call({"cmd": "render"})
            self.assertEqual(proc.stdin.writes, 1)

    def test_pos_cache_byte_limit(self):
        pipe = object.__new__(HayaiONNXPipeline)
        pipe.pos_w = np.zeros((256, 768), dtype=np.float32)
        pipe.pos_side = 16
        pipe.pos_grid = pipe.pos_w.reshape(16, 16, -1)
        pipe._pos_cache = {}
        pipe._pos_cache_bytes = 0
        pipe._pos_cache_limit = 4 * 16 * 16 * 768 * 4
        for nh, nw in ((16, 16), (15, 17), (14, 18), (13, 19), (12, 20), (11, 21), (10, 22), (9, 23)):
            pipe._pos_embed(nh, nw)
        self.assertLessEqual(pipe._pos_cache_bytes, pipe._pos_cache_limit)
        self.assertLessEqual(len(pipe._pos_cache), 4)
        self.assertEqual(pipe._pos_cache_bytes, sum(value.nbytes for value in pipe._pos_cache.values()))


class TestMaskValidation(unittest.TestCase):
    def test_validate_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            gray = os.path.join(tmp, "gray.png")
            Image.new("L", (120, 80), 255).save(gray)
            rgb = os.path.join(tmp, "rgb.png")
            Image.new("RGB", (120, 80), "white").save(rgb)
            small = os.path.join(tmp, "small.png")
            Image.new("L", (60, 40), 255).save(small)
            broken = os.path.join(tmp, "broken.png")
            with open(broken, "wb") as fh:
                fh.write(b"not image")
            self.assertEqual(validate_mask(gray, 120, 80), "")
            self.assertEqual(validate_mask(gray), "")
            self.assertEqual(validate_mask(rgb, 120, 80), "mask must be a single-channel grayscale image")
            self.assertEqual(validate_mask(small, 120, 80), "mask size mismatch")
            self.assertEqual(validate_mask(broken, 120, 80), "invalid mask image")


class TestRenderOutputOptions(unittest.TestCase):
    def test_parse_output_options(self):
        self.assertEqual(parse_output_options(None, None, "JPEG"), ("png", 95))
        self.assertEqual(parse_output_options("  JPG ", 80, "PNG"), ("jpeg", 80))
        self.assertEqual(parse_output_options("webp", 60, "PNG"), ("webp", 60))
        self.assertEqual(parse_output_options("original", 70, "PNG"), ("png", 70))
        self.assertEqual(parse_output_options("ORIGINAL", None, "JPEG"), ("jpeg", 95))
        self.assertEqual(parse_output_options("original", None, "WEBP"), ("webp", 95))
        self.assertEqual(parse_output_options("original", None, "GIF"), ("png", 95))
        with self.assertRaises(ValueError):
            parse_output_options("tiff", 90, "PNG")
        with self.assertRaises(ValueError):
            parse_output_options(123, 90, "PNG")
        for bad in (0, 96, -1, 80.5, True, "80"):
            with self.assertRaises(ValueError):
                parse_output_options("jpeg", bad, "PNG")

    def test_encode_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "render.png")
            pixels = np.random.default_rng(7).integers(0, 256, (48, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels, "RGB").save(src)
            self.assertEqual(encode_output(src, tmp, "a", "png", 95), src)
            jpg_low = encode_output(src, tmp, "b", "jpeg", 20)
            jpg_high = encode_output(src, tmp, "c", "jpeg", 95)
            webp = encode_output(src, tmp, "d", "webp", 50)
            with Image.open(jpg_low) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertEqual(im.mode, "RGB")
            with Image.open(webp) as im:
                self.assertEqual(im.format, "WEBP")
            self.assertLess(os.path.getsize(jpg_low), os.path.getsize(jpg_high))
            self.assertLess(os.path.getsize(jpg_high), os.path.getsize(src))
            self.assertEqual(parse_output_options("original", None, ""), ("png", 95))


class TestModelAndTranslateConfig(unittest.TestCase):
    def test_available_models_when_missing(self):
        with tempfile.TemporaryDirectory() as base:
            cfg = default_config(base)
            cfg.models.ocr_model = os.path.join(base, "missing-ocr")
            cfg.models.translator_model = os.path.join(base, "missing-translator.gguf")
            cfg.models.paddleocr_model = os.path.join(base, "missing-paddle.gguf")
            cfg.models.paddleocr_mmproj = os.path.join(base, "missing-mmproj.gguf")
            self.assertEqual(available_ocr_models(cfg), [])
            self.assertEqual(available_profiles(cfg), [])

    def test_manifest_optional_models(self):
        cfg = default_config(ROOT)
        self.assertEqual(len(resolve_entries(cfg)), 4)
        entries = resolve_entries(cfg, include_optional=True)
        self.assertEqual(len(entries), 6)
        optional = {entry["name"]: entry for entry in entries if not entry["required"]}
        self.assertIn("manga-ocr", optional)
        self.assertIn("paddleocr-vl-manga", optional)
        tree = "\n".join(tree_lines())
        self.assertIn("paddleocr-vl-manga/", tree)
        self.assertIn("(optional)", tree)

    def test_context_text(self):
        self.assertEqual(_context_text(None), ("", ""))
        self.assertEqual(_context_text("abc"), ("abc", ""))
        self.assertEqual(_context_text("x" * 2001), ("x" * 2001, ""))
        self.assertEqual(_context_text(123)[1], "context must be a string")

    def test_version_consistent(self):
        self.assertEqual(manga_server.__version__, "1.0.0")
        self.assertEqual(MangaRequestHandler.server_version, "manga-server/" + manga_server.__version__)


class TestPaddlePage(unittest.TestCase):
    def test_paddle_page_acquires_once(self):
        class FakeOCRMixin(OCRMixin):
            pass

        with tempfile.TemporaryDirectory() as directory:
            crops = []
            for name in ("a.png", "b.png"):
                path = os.path.join(directory, name)
                Image.new("RGB", (8, 8), "white").save(path)
                crops.append({"crop": path})

            class FakeML:
                def detect_page(self, image_path, out_dir, opts):
                    return {"blocks": crops}

            class FakeModels:
                def __init__(self):
                    self.acquired = 0
                    self.released = 0
                    self.inst = object()

                def acquire(self, name, exclusive=False):
                    self.acquired += 1
                    return self.inst

                def release(self, inst):
                    self.released += 1

            worker = FakeOCRMixin()
            worker.ml = FakeML()
            worker.cfg = SimpleNamespace(models=SimpleNamespace(paddleocr="paddleocr-vl-manga"))
            worker.models = FakeModels()
            with mock.patch("manga_server.llama_manager.mmocr_chat_completion", return_value={"content": "ok", "latency_ms": 5}):
                result = worker._paddle_page("image.png", directory, {})
            self.assertEqual(worker.models.acquired, 1)
            self.assertEqual(worker.models.released, 1)
            self.assertEqual([block["text"] for block in result["blocks"]], ["ok", "ok"])


class _FakeFont:
    def getlength(self, text):
        return float(len(text)) * 10.0


class TestTypesetLayout(unittest.TestCase):
    def test_cluster_lines_and_keep_bubbles_apart(self):
        entries = [
            {"index": 0, "rect": (10, 10, 100, 24), "angle": 0},
            {"index": 1, "rect": (12, 40, 96, 24), "angle": 0},
            {"index": 2, "rect": (400, 100, 80, 90), "angle": 0},
            {"index": 3, "rect": (520, 100, 80, 90), "angle": 0},
            {"index": 4, "rect": (12, 42, 90, 20), "angle": 20},
        ]
        groups = build_groups(entries)
        sets = [set(g["indices"]) for g in groups]
        self.assertIn({0, 1}, sets)
        self.assertIn({2}, sets)
        self.assertIn({3}, sets)
        self.assertIn({4}, sets)
        self.assertEqual(len(groups), 4)
        merged = [g for g in groups if set(g["indices"]) == {0, 1}][0]
        self.assertFalse(merged["vertical"])

    def test_build_groups_matches_bruteforce(self):
        random.seed(5)
        entries = []
        for i in range(60):
            entries.append({
                "index": i,
                "rect": (random.randrange(800), random.randrange(800), random.randrange(1, 180), random.randrange(1, 150)),
                "angle": random.choice((0, 5, 15, -10)),
            })
        parent = list(range(len(entries)))

        def find(i):
            while parent[i] != parent[parent[i]]:
                parent[i] = parent[parent[i]]
            return parent[i]

        geoms = [tuple(entry["rect"]) + (entry["angle"],) for entry in entries]
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                if boxes_should_merge(geoms[i], geoms[j]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
        expected = {}
        for i in range(len(entries)):
            expected.setdefault(find(i), []).append(i)
        actual = build_groups(entries)
        expected_groups = []
        for indices in expected.values():
            group_entries = [dict(entry) for entry in entries]
            for entry in group_entries:
                entry["group_root"] = find(entry["index"])
            expected_entries = [entry for entry in group_entries if entry["group_root"] == find(indices[0])]
            expected_groups.append({
                "indices": indices,
                "rect": __import__("typeset_layout").union_rect(entry["rect"] for entry in expected_entries),
                "angle": __import__("math").degrees(__import__("math").atan2(
                    sum(__import__("math").sin(__import__("math").radians(entry["angle"])) for entry in expected_entries),
                    sum(__import__("math").cos(__import__("math").radians(entry["angle"])) for entry in expected_entries),
                )),
            })
        self.assertEqual({frozenset(group["indices"]) for group in actual},
                         {frozenset(indices) for indices in expected.values()})
        for group in actual:
            expected_group = next(item for item in expected_groups if set(item["indices"]) == set(group["indices"]))
            self.assertEqual(group["rect"], expected_group["rect"])
            self.assertEqual(group["angle"], expected_group["angle"])

    def test_estimate_bubble_region_gray_cache(self):
        img = Image.new("RGB", (360, 300), "white")
        draw = ImageDraw.Draw(img)
        draw.ellipse((40, 30, 200, 240), fill=(250, 250, 250), outline=(0, 0, 0), width=3)
        self.assertEqual(estimate_bubble_region(img, (80, 75, 100, 110)),
                         estimate_bubble_region(img, (80, 75, 100, 110), gray=gray_array(img)))

    def test_cluster_vertical_columns_right_to_left(self):
        entries = [
            {"index": 0, "rect": (62, 12, 30, 88), "angle": 0},
            {"index": 1, "rect": (98, 10, 30, 90), "angle": 0},
        ]
        groups = build_groups(entries)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["indices"], [1, 0])
        self.assertTrue(groups[0]["vertical"])

    def test_kinsoku_rules(self):
        self.assertFalse(kinsoku_ok("啊", "！"))
        self.assertFalse(kinsoku_ok("的", "。"))
        self.assertFalse(kinsoku_ok("「", "啊"))
        self.assertFalse(kinsoku_ok("长", "ー"))
        self.assertTrue(kinsoku_ok("啊", "「"))
        self.assertTrue(kinsoku_ok("长", "的"))

    def test_balanced_wrap_equalizes_lines(self):
        lines = balanced_wrap("一二三四五六七八九十甲乙丙", lambda s: float(len(s)) * 10.0, 100.0)
        self.assertEqual(len(lines), 2)
        self.assertEqual(sorted(len(line) for line in lines), [6, 7])

    def test_balanced_wrap_obeys_kinsoku(self):
        text = "他说的是「不要放弃」这句话。真的吗！？"
        for width in (70.0, 90.0, 110.0, 130.0):
            lines = balanced_wrap(text, lambda s: float(len(s)) * 10.0, width)
            self.assertTrue(lines)
            for line in lines:
                self.assertNotIn(line[0], "。、，！？」』）…ー")
                self.assertNotIn(line[-1], "「『（")

    def test_vertical_tokens_and_balanced_columns(self):
        tokens = vertical_tokens("「是杰尔玛66的招式！！」")
        self.assertEqual(tokens[0], "﹁")
        self.assertEqual(tokens[-1], "﹂")
        self.assertIn("66", tokens)
        self.assertIn("︕", tokens)
        fake = _FakeFont()
        self.assertGreater(vertical_token_height(("66", "66"), 10, fake), vertical_token_height(("是", "是"), 10, fake))
        cols = vertical_columns_for_size("一二三四五六七", fake, 10, 10.2 * 3 + 0.5)
        self.assertEqual(len(cols), 3)
        heights = [round(sum(h for _, h in col) / 10.2) for col in cols]
        self.assertEqual(sorted(heights), [2, 2, 3])

    def test_unrotate_dimensions(self):
        self.assertEqual(unrotate_dimensions(100, 100, 0), (100.0, 100.0))
        uw, uh = unrotate_dimensions(100, 100, 30)
        self.assertAlmostEqual(uw, 73.2, delta=1.0)
        self.assertAlmostEqual(uh, 73.2, delta=1.0)
        uw2, uh2 = unrotate_dimensions(160, 80, 15)
        self.assertLess(uw2, 160.0)
        self.assertLess(uh2, 80.0)

    def test_vertical_shaper_uses_vertical_glyphs(self):
        shaper = VerticalShaper(load_config(os.path.join(ROOT, "config.yaml")).paths.font_bold)
        if not shaper.available:
            self.skipTest("uharfbuzz unavailable")
        nominal = shaper._font.get_nominal_glyph(ord("ー"))
        glyphs = shaper.shape_glyphs("ー", 32)
        self.assertEqual(len(glyphs), 1)
        self.assertNotEqual(glyphs[0]["gid"], nominal)
        self.assertGreater(int(glyphs[0]["mask"].sum()), 0)
        period = shaper.shape_glyphs("。", 32)
        self.assertTrue(period)
        self.assertNotEqual(period[0]["gid"], shaper._font.get_nominal_glyph(ord("。")))

    def test_bubble_region_light_and_dark(self):
        img = Image.new("RGB", (360, 300), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.ellipse((40, 30, 200, 240), fill=(250, 250, 250), outline=(0, 0, 0), width=3)
        info = estimate_bubble_region(img, (80, 75, 100, 110))
        self.assertTrue(info["detected"])
        self.assertEqual(info["polarity"], "light")
        self.assertGreater(info["region"][2], 100)
        dark = Image.new("RGB", (360, 300), (255, 255, 255))
        ddraw = ImageDraw.Draw(dark)
        ddraw.ellipse((40, 30, 220, 250), fill=(20, 20, 20), outline=(0, 0, 0), width=3)
        dinfo = estimate_bubble_region(dark, (90, 80, 100, 110))
        self.assertTrue(dinfo["detected"])
        self.assertEqual(dinfo["polarity"], "dark")
        self.assertLess(dinfo["bg_luma"], 60.0)


class TestTypesetEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.font_path = load_config(os.path.join(ROOT, "config.yaml")).paths.font_bold
        cls.ts = Typesetter(cls.font_path)

    def _bubble_canvas(self, dark=False):
        img = Image.new("RGB", (420, 340), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        fill = (20, 20, 20) if dark else (252, 252, 252)
        draw.ellipse((50, 30, 370, 310), fill=fill, outline=(0, 0, 0), width=3)
        return img

    def test_engine_clusters_lines_and_keeps_items(self):
        img = self._bubble_canvas()
        blocks = [
            {"id": "a", "bbox": {"x": 115, "y": 100, "w": 190, "h": 28}, "tgt": "第一行文字"},
            {"id": "b", "bbox": {"x": 117, "y": 134, "w": 185, "h": 28}, "tgt": "第二行文字"},
            {"id": "c", "bbox": {"x": 115, "y": 172, "w": 100, "h": 20}, "tgt": ""},
        ]
        out, items = self.ts.typeset(img, blocks)
        self.assertEqual([it["id"] for it in items], ["a", "b", "c"])
        self.assertEqual(items[2]["status"], "empty")
        self.assertEqual(items[0]["status"], "ok")
        self.assertEqual(items[1]["status"], "ok")
        self.assertEqual(items[0]["layout"], items[1]["layout"])
        self.assertEqual(len(self.ts.last_meta), 1)
        self.assertEqual(set(self.ts.last_meta[0]["ids"]), {"a", "b"})
        self.assertIsNot(out.getpixel((200, 330)), None)

    def test_engine_dark_bubble_uses_light_text(self):
        img = self._bubble_canvas(dark=True)
        before = sum(1 for x in range(120, 300, 2) for y in range(130, 210, 2) if img.getpixel((x, y))[0] > 200)
        out, items = self.ts.typeset(img, [{"id": "d", "bbox": {"x": 130, "y": 135, "w": 160, "h": 70}, "tgt": "黑暗白字"}])
        after = sum(1 for x in range(120, 300, 2) for y in range(130, 210, 2) if out.getpixel((x, y))[0] > 200)
        self.assertEqual(items[0]["status"], "ok")
        self.assertLess(self.ts.last_meta[0]["bg_luma"], 100.0)
        self.assertGreater(after, before + 20)

    def test_engine_angle_and_overflow(self):
        img = Image.new("RGB", (420, 260), (255, 255, 255))
        out, items = self.ts.typeset(img, [
            {"id": "a", "bbox": {"x": 110, "y": 90, "w": 180, "h": 64, "angle": 15}, "tgt": "旋转测试ABCD"},
        ])
        self.assertEqual(items[0]["status"], "ok")
        self.assertEqual(items[0]["layout"], "horizontal")
        dark_pixels = sum(1 for x in range(80, 340, 2) for y in range(60, 200, 2) if out.getpixel((x, y))[0] < 128)
        self.assertGreater(dark_pixels, 20)
        out2, items2 = self.ts.typeset(Image.new("RGB", (260, 160), (255, 255, 255)), [
            {"id": "x", "bbox": {"x": 90, "y": 60, "w": 20, "h": 20}, "tgt": "这是一个非常非常长的无法容纳的句子"},
        ])
        self.assertEqual(items2[0]["status"], "failed")
        self.assertEqual(items2[0]["error"], "text overflow")
        self.assertEqual(items2[0]["layout"], "horizontal")
        self.assertTrue(self.ts.last_meta[0]["overflow"])
    def test_engine_constrain_multiple_blocks(self):
        img = Image.new("RGB", (420, 300), "white")
        boxes = [(20, 20, 100, 40), (200, 160, 100, 40)]
        out, items = self.ts.typeset(img, [
            {"id": "a", "bbox": dict(zip(("x", "y", "w", "h"), boxes[0])), "tgt": "第一块文字"},
            {"id": "b", "bbox": dict(zip(("x", "y", "w", "h"), boxes[1])), "tgt": "第二块文字"},
        ], constrain=True)
        self.assertTrue(all(item["status"] == "ok" for item in items))
        for x, y, w, h in boxes:
            dark = sum(1 for px in range(x, x + w) for py in range(y, y + h)
                       if out.getpixel((px, py))[0] < 128)
            self.assertGreater(dark, 0)
        outside = 0
        for x in range(out.width):
            for y in range(out.height):
                if not any(bx <= x < bx + bw and by <= y < by + bh for bx, by, bw, bh in boxes):
                    outside += out.getpixel((x, y))[0] < 128
        self.assertEqual(outside, 0)

    def test_engine_constrain_adjacent_blocks(self):
        img = Image.new("RGB", (420, 300), "white")
        out, items = self.ts.typeset(img, [
            {"id": "a", "bbox": {"x": 115, "y": 100, "w": 190, "h": 28}, "tgt": "第一行文字"},
            {"id": "b", "bbox": {"x": 117, "y": 134, "w": 185, "h": 28}, "tgt": "第二行文字"},
        ], constrain=True)
        self.assertTrue(all(item["status"] == "ok" for item in items))
        for box in ((115, 100, 190, 28), (117, 134, 185, 28)):
            x, y, w, h = box
            self.assertGreater(sum(1 for px in range(x, x + w) for py in range(y, y + h)
                                   if out.getpixel((px, py))[0] < 128), 0)
        gap_dark = sum(1 for x in range(115, 305) for y in range(129, 134)
                       if out.getpixel((x, y))[0] < 128)
        self.assertEqual(gap_dark, 0)
        self.assertEqual(len(self.ts.last_meta), 2)

    def test_engine_constrain_rotated(self):
        img = Image.new("RGB", (420, 300), "white")
        out, items = self.ts.typeset(img, [
            {"id": "a", "bbox": {"x": 110, "y": 90, "w": 180, "h": 64, "angle": 15}, "tgt": "旋转测试"},
        ], constrain=True)
        self.assertEqual(items[0]["status"], "ok")
        outside = 0
        for x in range(out.width):
            for y in range(out.height):
                if not (109 <= x <= 290 and 89 <= y <= 154):
                    outside += out.getpixel((x, y))[0] < 128
        self.assertEqual(outside, 0)


class TestBoxSplit(unittest.TestCase):
    def test_vertical_split_preserves_gap(self):
        mask = np.zeros((220, 160), dtype=bool)
        mask[20:80, 40:55] = True
        mask[20:80, 70:85] = True
        mask[110:165, 30:45] = True
        mask[110:165, 60:75] = True
        parts = split_box_rect(mask, (20, 10, 80, 170))
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0], (20.0, 10.0, 80.0, 70.0))
        self.assertEqual(parts[1], (20.0, 110.0, 80.0, 70.0))
        self.assertEqual(parts[1][1] - (parts[0][1] + parts[0][3]), 30.0)

    def test_vertical_single_column_tail_not_split(self):
        mask = np.zeros((220, 160), dtype=bool)
        mask[20:80, 40:55] = True
        mask[20:80, 70:85] = True
        mask[110:165, 60:75] = True
        rect = (20, 10, 80, 170)
        self.assertEqual(split_box_rect(mask, rect), [rect])

    def test_vertical_small_gap_not_split(self):
        mask = np.zeros((220, 160), dtype=bool)
        mask[20:80, 40:55] = True
        mask[20:80, 70:85] = True
        mask[92:150, 30:45] = True
        mask[92:150, 60:75] = True
        rect = (20, 10, 80, 170)
        self.assertEqual(split_box_rect(mask, rect), [rect])

    def test_horizontal_multi_line_split_but_single_line_not(self):
        mask = np.zeros((140, 220), dtype=bool)
        mask[20:32, 25:80] = True
        mask[40:52, 25:80] = True
        mask[20:32, 110:170] = True
        mask[40:52, 110:170] = True
        parts = split_box_rect(mask, (20, 10, 160, 60))
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0], (20.0, 10.0, 60.0, 60.0))
        self.assertEqual(parts[1], (110.0, 10.0, 70.0, 60.0))
        single = np.zeros((140, 220), dtype=bool)
        single[20:32, 25:80] = True
        single[20:32, 110:170] = True
        rect = (20, 10, 160, 60)
        self.assertEqual(split_box_rect(single, rect), [rect])


class TestTextMask(unittest.TestCase):
    def test_clip_mask_keeps_only_blocks_with_padding(self):
        mask = np.zeros((100, 120), dtype=np.uint8)
        mask[10:40, 10:40] = 255
        mask[70:95, 70:110] = 255
        boxes = [{"bbox": {"x": 12, "y": 12, "w": 20, "h": 20}}]
        out = np.asarray(clip_mask_to_blocks(mask, boxes))
        self.assertEqual(out.shape, mask.shape)
        self.assertTrue((out[10:36, 10:36] == 255).all())
        self.assertTrue((out[0:10, :] == 0).all())
        self.assertTrue((out[36:, :] == 0).all())
        self.assertTrue((out[:, 36:] == 0).all())
        self.assertTrue((out[70:95, 70:110] == 0).all())

    def test_clip_mask_handles_image_and_tuple_boxes(self):
        mask = Image.new("L", (80, 60), 0)
        mask.paste(255, (20, 20, 40, 40))
        out = np.asarray(clip_mask_to_blocks(mask, [(0, 0, 10, 10), (18, 18, 10, 10)]))
        self.assertEqual(int((out == 255).sum()), 12 * 12)
        self.assertEqual(int(out[19, 20]), 0)
        self.assertEqual(int(out[20, 20]), 255)
        self.assertEqual(int(out[31, 31]), 255)
        self.assertEqual(int(out[32, 30]), 0)
        self.assertEqual(int(out[20, 32]), 0)
        self.assertEqual(int(out[20, 19]), 0)
        empty = np.asarray(clip_mask_to_blocks(mask, []))
        self.assertEqual(int(empty.max()), 0)

    def test_clip_mask_clamps_out_of_bounds_boxes(self):
        mask = np.full((20, 20), 255, dtype=np.uint8)
        out = np.asarray(clip_mask_to_blocks(mask, [{"bbox": {"x": -5, "y": -5, "w": 10, "h": 10}}]))
        self.assertEqual(int((out == 255).sum()), 9 * 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
