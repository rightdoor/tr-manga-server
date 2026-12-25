"""Hayai OCR ONNX inference pipeline with naflex preprocessing and batched decoding."""
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer


@lru_cache(maxsize=16384)
def _naflex_target_size(
    height: int,
    width: int,
    max_patches: int = 256,
    patch_size: int = 16,
    min_patches: int = 64,
    max_scale: float = 4.0,
) -> Tuple[int, int, int, int]:
    scale_min, scale_max = 1e-5, max_scale
    while (scale_max - scale_min) >= 1e-5:
        scale = 0.5 * (scale_min + scale_max)
        th = max(patch_size, int(math.ceil(height * scale / patch_size)) * patch_size)
        tw = max(patch_size, int(math.ceil(width * scale / patch_size)) * patch_size)
        if (th // patch_size) * (tw // patch_size) <= max_patches:
            scale_min = scale
        else:
            scale_max = scale

    th = max(patch_size, int(math.ceil(height * scale_min / patch_size)) * patch_size)
    tw = max(patch_size, int(math.ceil(width * scale_min / patch_size)) * patch_size)
    nh, nw = th // patch_size, tw // patch_size

    if nh * nw < min_patches:
        s_min, s_max = scale_min, 100.0
        target_min = min(min_patches, max_patches)
        while (s_max - s_min) >= 1e-5:
            s = 0.5 * (s_min + s_max)
            th = max(patch_size, int(math.ceil(height * s / patch_size)) * patch_size)
            tw = max(patch_size, int(math.ceil(width * s / patch_size)) * patch_size)
            if (th // patch_size) * (tw // patch_size) <= target_min:
                s_min = s
            else:
                s_max = s
        th = max(patch_size, int(math.ceil(height * s_min / patch_size)) * patch_size)
        tw = max(patch_size, int(math.ceil(width * s_min / patch_size)) * patch_size)
        nh, nw = th // patch_size, tw // patch_size

    return th, tw, nh, nw


@lru_cache(maxsize=16384)
def _select_best_max_patches(
    height: int,
    width: int,
    patch_size: int = 16,
    min_patches: int = 64,
    max_scale: float = 4.0,
) -> Tuple[int, int, int]:
    info: Dict[int, Tuple[int, float, int]] = {}
    for mp in (128, 192, 256, 384):
        th, tw, nh, nw = _naflex_target_size(height, width, mp, patch_size, min_patches, max_scale)
        m_vis = ((nh + 1) // 2) * ((nw + 1) // 2)
        info[mp] = (nh * nw, min(th / max(1, height), tw / max(1, width)), m_vis)

    n128, s128, m128 = info[128]
    n192, s192, m192 = info[192]
    n256, s256, m256 = info[256]
    n384, _, m384 = info[384]

    if n128 == n384:
        return 128, n128, m128

    h_safe, w_safe = max(1, height), max(1, width)
    aspect = max(h_safe, w_safe) / min(h_safe, w_safe)
    w_over_h = w_safe / h_safe
    is_square = 0.77 <= w_over_h <= 1.30
    is_horizontal = w_over_h > 1.30

    if not is_square:
        if not is_horizontal and s128 >= 1.65 and aspect < 3.8:
            return 128, n128, m128
        if is_horizontal and s128 >= 2.35 and aspect < 3.2:
            return 128, n128, m128

    if n384 > n256:
        if (
            s256 < 1.28
            or (is_square and s256 < 2.20)
            or (is_horizontal and s256 < 1.45)
            or (aspect >= 3.8 and s256 < 1.75)
            or (aspect >= 5.0 and s256 < 2.20)
        ):
            return 384, n384, m384

    if n192 == n128:
        return 128, n128, m128
    if n256 == n192:
        return 192, n192, m192
    if not is_square:
        if not is_horizontal and s192 >= 1.55 and aspect < 3.6:
            return 192, n192, m192
        if is_horizontal and s192 >= 1.85 and aspect < 3.0:
            return 192, n192, m192

    return 256, n256, m256


class HayaiONNXPipeline:
    def __init__(
        self,
        model_dir: Union[str, Path],
        precision: str = "int8",  
        providers: Optional[List[str]] = None,
        num_threads: Optional[int] = None,
    ):
        d = Path(model_dir)
        self.meta = json.loads((d / "hayai_onnx_config.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        # Compatibility for tokenizers >=1.0 where decode/encode removed
        _tok_json = json.loads((d / "tokenizer.json").read_text())
        vocab = _tok_json.get("model", {}).get("vocab", {})
        self._id_to_token = {int(v): k for k, v in vocab.items()} if vocab else {}
        # added_tokens also may contain special tokens
        for tok in _tok_json.get("added_tokens", []):
            tid = tok.get("id")
            content = tok.get("content")
            if tid is not None and content is not None and tid not in self._id_to_token:
                self._id_to_token[int(tid)] = content
        self.pos_w = np.load(d / "pos_embedding.npy")
        self.pos_side = int(round(self.pos_w.shape[0] ** 0.5))
        self.pos_grid = self.pos_w.reshape(self.pos_side, self.pos_side, -1).astype(np.float32)
        self._pos_cache = {}
        self._pos_cache_bytes = 0
        self._pos_cache_limit = 64 << 20

        if providers is None:
            avail = ort.get_available_providers()
            if precision in ("int8", "int4") or "CUDAExecutionProvider" not in avail:
                providers = ["CPUExecutionProvider"]
            else:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is not None:
            sess_opts.intra_op_num_threads = int(num_threads)
            sess_opts.inter_op_num_threads = 1
        elif providers == ["CPUExecutionProvider"]:
            sess_opts.intra_op_num_threads = os.cpu_count() or 4
            sess_opts.inter_op_num_threads = 1

        suffix = "" if precision == "fp32" else f"_{precision}"
        pref = d / f"hayai_prefill{suffix}.onnx"
        decc = d / f"hayai_decode{suffix}.onnx"
        if not pref.exists() or not decc.exists():
            # fallback to fp32 filenames used in this repo
            pref = d / "hayai_prefill.onnx"
            decc = d / "hayai_decode.onnx"
        self.prefill_sess = ort.InferenceSession(str(pref), sess_opts, providers=providers)
        self.decode_sess = ort.InferenceSession(str(decc), sess_opts, providers=providers)

    def _pos_embed(self, nh: int, nw: int) -> np.ndarray:
        key = (nh, nw)
        cached = self._pos_cache.get(key)
        if cached is not None:
            self._pos_cache[key] = self._pos_cache.pop(key)
            return cached

        def _aa_1d(out_sz: int, in_sz: int) -> np.ndarray:
            scale = float(in_sz) / float(out_sz)
            invscale = (1.0 / scale) if scale > 1.0 else 1.0
            centers = scale * (np.arange(out_sz, dtype=np.float32) + 0.5)
            j = np.arange(in_sz, dtype=np.float32) + 0.5
            w = np.maximum(0.0, 1.0 - np.abs(j[None, :] - centers[:, None]) * invscale)
            return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

        wh = _aa_1d(nh, self.pos_side)
        ww = _aa_1d(nw, self.pos_side)
        result = np.einsum("ih,jw,hwd->ijd", wh, ww, self.pos_grid).reshape(nh * nw, -1)
        size = int(result.nbytes)
        if size > self._pos_cache_limit:
            return result
        while self._pos_cache and self._pos_cache_bytes + size > self._pos_cache_limit:
            old_key = next(iter(self._pos_cache))
            old_value = self._pos_cache.pop(old_key)
            self._pos_cache_bytes -= int(old_value.nbytes)
        self._pos_cache[key] = result
        self._pos_cache_bytes += size
        return result

    def _preprocess(self, images: List[Image.Image], max_patches: Union[int, str] = "auto"):
        ps = self.meta["patch_size"]
        min_p = self.meta["min_patches"]
        ms = self.meta["max_scale"]
        mult = self.meta["pad_to_multiple_of"]
        patch_dim = ps * ps * 3

        decoded = []
        for im in images:
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            w, h = rgb.size
            mp = _select_best_max_patches(h, w, ps, min_p, ms)[0] if max_patches == "auto" else max(1, min(int(max_patches), 1024))
            th, tw, nh, nw = _naflex_target_size(h, w, mp, ps, min_p, ms)
            if (tw, th) != (w, h):
                rgb = rgb.resize((tw, th), resample=Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
            patches = arr.reshape(nh, ps, nw, ps, 3).transpose(0, 2, 1, 3, 4).reshape(nh * nw, patch_dim)
            decoded.append((patches, nh, nw))

        b = len(decoded)
        max_valid = max(nh * nw for _, nh, nw in decoded)
        n_keep = max(mult, ((max_valid + mult - 1) // mult) * mult)

        pv = np.zeros((b, n_keep, patch_dim), dtype=np.float32)
        pos_embeds = np.zeros((b, n_keep, self.pos_w.shape[1]), dtype=np.float32)
        spatial_shapes = np.empty((b, 2), dtype=np.int64)

        for j, (patches, nh, nw) in enumerate(decoded):
            np_j = nh * nw
            pv[j, :np_j] = patches.astype(np.float32) * (2.0 / 255.0) - 1.0
            pos_embeds[j, :np_j] = self._pos_embed(nh, nw)
            spatial_shapes[j] = (nh, nw)

        ho = (spatial_shapes[:, 0] + 1) // 2
        wo = (spatial_shapes[:, 1] + 1) // 2
        l_vis = int(np.max(ho * wo))
        l_vis_arange = np.arange(l_vis, dtype=np.int64)
        return pv, pos_embeds, spatial_shapes, l_vis_arange

    def _run_batch(self, images: List[Image.Image], max_patches: Union[int, str], max_new_tokens: int) -> List[str]:
        b = len(images)
        bos = self.meta["bos_token_id"]
        eos = self.meta["eos_token_id"]
        pad = self.meta["pad_token_id"]

        pv, pos_embeds, spatial_shapes, l_vis_arange = self._preprocess(images, max_patches=max_patches)
        bos_ids = np.full((b, 1), bos, dtype=np.int64)

        logits, k_cache, v_cache, vis_valid = self.prefill_sess.run(
            None,
            {
                "pixel_values": pv,
                "pos_embeds": pos_embeds,
                "spatial_shapes": spatial_shapes,
                "bos_ids": bos_ids,
                "l_vis_arange": l_vis_arange,
            },
        )

        nxt = np.argmax(logits, axis=-1).astype(np.int64)
        unfinished = (nxt != eos) & (nxt != pad)
        sequences = [[int(t)] for t in nxt]
        past_attn_mask = np.concatenate([vis_valid, np.ones((b, 1), dtype=np.int64)], axis=1)

        for step in range(1, max_new_tokens):
            if not np.any(unfinished):
                break
            logits, k_cache, v_cache = self.decode_sess.run(
                None,
                {
                    "input_ids": nxt[:, None],
                    "past_attention_mask": past_attn_mask,
                    "position_id": np.array([step], dtype=np.int64),
                    "k_cache_in": k_cache,
                    "v_cache_in": v_cache,
                },
            )
            past_attn_mask = np.concatenate([past_attn_mask, np.ones((b, 1), dtype=np.int64)], axis=1)
            nxt = np.where(unfinished, np.argmax(logits, axis=-1).astype(np.int64), pad)
            for j in range(b):
                if unfinished[j]:
                    sequences[j].append(int(nxt[j]))
            unfinished &= (nxt != eos) & (nxt != pad)

        # --- robust ByteLevel decoder for tokenizers 1.x (GPT-2 byte->unicode mapping) ---
        def _get_byte_decoder():
            # cache on self
            if hasattr(self, "_byte_decoder"):
                return self._byte_decoder
            bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
            cs = bs[:]
            n = 0
            for b in range(2**8):
                if b not in bs:
                    bs.append(b)
                    cs.append(2**8 + n)
                    n += 1
            cs = [chr(c) for c in cs]
            dec_map = dict(zip(cs, bs))  # char -> byte
            self._byte_decoder = dec_map
            return dec_map

        def _byte_decode(s: str) -> str:
            # join of BPE tokens may contain Ġ (space) and Ċ (newline) markers - keep them as per ByteLevel spec
            # Standard byte-level decode: each unicode char mapped to byte, then bytes -> utf-8
            bdec = _get_byte_decoder()
            # fast path: build bytearray, replacing Ġ and Ċ specially? In ByteLevel, Ġ maps to space byte 32 via decoder mapping?
            # Actually Ġ is char U+0120 which is in mapping to byte 32? Let's check: mapping includes 256 entries, Ġ should map to 32.
            # So we can just use mapping for all chars, then utf-8 decode
            out = bytearray()
            for ch in s:
                bt = bdec.get(ch)
                if bt is not None:
                    out.append(bt)
                else:
                    # char not in byte mapping -> likely already valid unicode (e.g. leftover)
                    # flush pending bytes
                    if out:
                        try:
                            # try utf-8
                            decoded_part = out.decode("utf-8")
                            # keep for later concatenation via list - but we handle via two-phase below simpler:
                            # we will decode whole out when encountering non-byte char, but we lose intermix.
                            # Instead treat as: decode what we have and keep char
                            pass
                        except Exception:
                            pass
                    # If char is not in mapping, it's likely a special or CJK directly? Keep as char byte fallback will handle
                    # We'll handle mixed case by splitting
                    # For simplicity, we now attempt incremental: if we have bytes pending, decode them first to string buffer
                    # We'll use separate buffer outside
                    pass
            # Actually need proper mixed handling: iterate and accumulate
            # Re-do with proper buffer
            bdec_map = bdec
            res_parts = []
            cur = bytearray()
            for ch in s:
                bt = bdec_map.get(ch)
                if bt is not None:
                    cur.append(bt)
                else:
                    if cur:
                        try:
                            res_parts.append(cur.decode("utf-8", errors="replace"))
                        except Exception:
                            res_parts.append(cur.decode("latin-1"))
                        cur = bytearray()
                    res_parts.append(ch)
            if cur:
                try:
                    res_parts.append(cur.decode("utf-8", errors="replace"))
                except Exception:
                    res_parts.append(cur.decode("latin-1"))
            return "".join(res_parts)

        def _try_decoder(token_list):
            if not token_list:
                return ""
            dec_obj = getattr(self.tokenizer, "decoder", None)
            # Level 1: attempt tokenizer decoder (may succeed on some versions)
            if dec_obj is not None and hasattr(dec_obj, "decode"):
                try:
                    s = dec_obj.decode(token_list)
                    if isinstance(s, list):
                        s = "".join(s)
                    if s:
                        # even if decoder returns something, ensure byte-level fix if mojibake indicators present
                        if any(c in s for c in ["Ã", "ã", "ĥ", "ł", "Â"]):
                            fixed = _byte_decode(s)
                            # prefer fixed if it looks more like CJK/ascii
                            if fixed and fixed != s:
                                return fixed.strip()
                        return s.strip()
                except Exception:
                    pass
            # Level 2: manual byte decode of joined tokens (canonical fix)
            try:
                joined = "".join(token_list)
                # handle GPT-2 prefixes: Ġ = space
                # _byte_decode will handle via mapping, but also convert markers if mapping yields space/newline already
                decoded = _byte_decode(joined)
                # replace ByteLevel special markers if still present (fallback)
                decoded = decoded.replace("Ġ", " ").replace("Ċ", "\n").replace("▁", " ")
                return decoded.strip()
            except Exception:
                pass
            # Level 3: last resort raw join
            try:
                return "".join(token_list).replace("Ġ", " ").replace("Ċ", "\n").replace("▁", " ").strip()
            except Exception:
                return ""

        def _decode_ids(ids_list):
            specials = {"[PAD]", "[UNK]", "[BOS]", "[EOS]", "<pad>", "<unk>", "<s>", "</s>"}
            id_map = getattr(self, "_id_to_token", None) or {}
            toks = []
            for tid in ids_list:
                t = id_map.get(int(tid), "")
                if not t:
                    try:
                        m = getattr(self.tokenizer, "model", None)
                        if m is not None and hasattr(m, "id_to_token"):
                            t = m.id_to_token(int(tid)) or ""
                    except Exception:
                        t = ""
                if not t or t in specials:
                    continue
                toks.append(t)
            if not toks:
                return ""
            s = _try_decoder(toks)
            return s.strip() if s else ""

        out = []
        for seq in sequences:
            ids = [t for t in seq if t not in (bos, eos, pad)]
            out.append(_decode_ids(ids))
        return out

    def ocr(
        self,
        images: Union[Image.Image, List[Image.Image]],
        max_patches: Union[int, str] = "auto",
        max_new_tokens: int = 128,
        batch_size: int = 32,
    ) -> Union[str, List[str]]:
        single = not isinstance(images, (list, tuple))
        img_list = [images] if single else list(images)

        if not single and max_patches == "auto" and len(img_list) > 1:
            ps, min_p, ms = self.meta["patch_size"], self.meta["min_patches"], self.meta["max_scale"]
            buckets: Dict[int, List[Tuple[int, int, int]]] = {128: [], 192: [], 256: [], 384: []}
            for idx, im in enumerate(img_list):
                w, h = im.size
                mp, npatch, m_vis = _select_best_max_patches(h, w, ps, min_p, ms)
                buckets[mp].append((idx, m_vis, npatch))

            results = [""] * len(img_list)
            for mp in (128, 192, 256, 384):
                items = sorted(buckets[mp], key=lambda x: (x[1], x[2]))
                for start in range(0, len(items), batch_size):
                    chunk = items[start:start + batch_size]
                    preds = self._run_batch([img_list[c[0]] for c in chunk], mp, max_new_tokens)
                    for (orig_idx, _, _), pred in zip(chunk, preds):
                        results[orig_idx] = pred
            return results

        out = self._run_batch(img_list, max_patches, max_new_tokens)
        return out[0] if single else out


if __name__ == "__main__":
    pipe = HayaiONNXPipeline("./hayai_onnx", precision="int8")  
    img = Image.open("example.png")
    print(pipe.ocr(img, max_patches="auto"))
