"""Translation helpers, fixed to murasaki-4b only (strong tier)."""
import os

from .domain import DEFAULT_PROFILE, MURASAKI, REFINE_PROFILE
from .llama_manager import chat_completion


def normalize_translator(model):
    if model is not None and not isinstance(model, str):
        raise ValueError("translator model must be a string")
    value = (model or "").strip().lower()
    if value in ("", "auto", "murasaki", "murasaki-4b", "murasaki-4b-v0.3", "murasaki-4b-v0.3-q4_k_m"):
        return MURASAKI
    raise ValueError(f"unsupported translator model: {model}")


def resolve_translator(profile, model=None):
    if profile is not None and not isinstance(profile, str):
        raise ValueError("profile must be a string")
    if model is not None:
        parsed = normalize_translator(model)
        if parsed:
            return parsed
    return MURASAKI


def translator_ready(cfg, name):
    if name == MURASAKI:
        return os.path.isfile(cfg.models.translator_model) and os.path.getsize(cfg.models.translator_model) > 0
    if name == "paddleocr-vl-manga":
        return os.path.isfile(cfg.models.paddleocr_model) and os.path.isfile(cfg.models.paddleocr_mmproj)
    return False


def paddleocr_ready(cfg):
    return translator_ready(cfg, "paddleocr-vl-manga")


def available_ocr_models(cfg):
    out = []
    if os.path.isdir(cfg.models.ocr_model) and os.path.isfile(os.path.join(cfg.models.ocr_model, "tokenizer.json")):
        out.append("hayai")
    if paddleocr_ready(cfg):
        out.append("paddleocr-vl-manga")
    return out


def available_translators(cfg):
    out = []
    if translator_ready(cfg, MURASAKI):
        out.append(MURASAKI)
    return out


def available_profiles(cfg):
    if translator_ready(cfg, MURASAKI):
        return [DEFAULT_PROFILE, REFINE_PROFILE]
    return []


def build_translate_messages(src, profile, ctx_text, glossary):
    system = "你是专业的日语漫画翻译。请把用户提供的日文漫画文本翻译成自然、口语化的简体中文，保留人物语气和标点。只输出最终译文，不要输出解释、注释或思考过程。"
    if ctx_text and str(ctx_text).strip():
        system += "\n上下文信息：" + str(ctx_text).strip()
    if glossary:
        parts = [f"{k}={glossary[k]}" for k in sorted(glossary.keys())]
        system += "\n术语表（原文=译文）：" + "；".join(parts)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": src},
    ]


def clean_translation(content):
    open_tag = "<" + "think>"
    close_tag = "<" + "/think>"
    s = (content or "").strip()
    idx = s.rfind(close_tag)
    if idx >= 0:
        s = s[idx + len(close_tag):].strip()
    if s.startswith(open_tag):
        idx = s.find(close_tag)
        if idx >= 0:
            s = s[idx + len(close_tag):].strip()
    s = s.replace(open_tag, "").replace(close_tag, "").strip()
    if s.startswith("译文："):
        s = s[len("译文："):]
    if s.startswith("翻译："):
        s = s[len("翻译："):]
    s = s.strip()
    if len(s) >= 2:
        if (s.startswith("“") and s.endswith("”")) or (s.startswith('"') and s.endswith('"')):
            s = s[1:-1].strip()
    return s


def translate_llama(inst, src, profile, ctx_text, glossary, temperature):
    msgs = build_translate_messages(src, profile, ctx_text, glossary)
    res = chat_completion(inst, msgs, 1200, temperature)
    usage = res.get("usage") or {}
    return clean_translation(res.get("content") or ""), {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }
