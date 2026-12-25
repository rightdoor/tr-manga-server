"""Model manifest loading, path resolution, and verification helpers."""
import hashlib
import os

import yaml


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def manifest_path():
    return os.path.join(project_root(), "models.manifest.yaml")


def load_manifest(path=None):
    with open(path or manifest_path(), "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError("models.manifest.yaml root must be a mapping")
    models = data.get("models")
    fonts = data.get("fonts")
    if not isinstance(models, list):
        models = []
    if not isinstance(fonts, list):
        fonts = []
    data["models"] = models
    data["fonts"] = fonts
    return data


def human_size(value):
    try:
        size = float(value or 0)
    except (TypeError, ValueError):
        size = 0.0
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            if unit == "B":
                return "%d %s" % (int(size), unit)
            return "%.1f %s" % (size, unit)
        size /= 1024.0
    return "%.1f TiB" % size


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _model_file_path(cfg, name, rel):
    if name == "comic-text-detector":
        return cfg.models.detector
    if name == "hayai-ocr":
        return os.path.join(cfg.models.ocr_model, rel)
    if name == "murasaki-4b":
        return cfg.models.translator_model
    if name == "lama-manga":
        return cfg.models.lama
    return os.path.join(cfg.paths.models, name, rel)


def _model_root(cfg, name):
    if name == "comic-text-detector":
        return cfg.models.detector
    if name == "hayai-ocr":
        return cfg.models.ocr_model
    if name == "murasaki-4b":
        return cfg.models.translator_model
    if name == "lama-manga":
        return cfg.models.lama
    return os.path.join(cfg.paths.models, name)


def resolve_entries(cfg, manifest=None, include_optional=False):
    manifest = manifest or load_manifest()
    groups = [(manifest.get("models") or [], True)]
    if include_optional:
        groups.append((manifest.get("optional_models") or [], False))
    entries = []
    for models, default_required in groups:
        for model in models:
            name = str(model.get("name") or "")
            files = []
            for item in model.get("files") or []:
                rel = str(item.get("path") or "")
                files.append({
                    "path": rel,
                    "full_path": _model_file_path(cfg, name, rel),
                    "size": int(item.get("size") or 0),
                    "sha256": str(item.get("sha256") or ""),
                })
            entries.append({
                "name": name,
                "kind": str(model.get("kind") or ""),
                "root": _model_root(cfg, name),
                "required": bool(model.get("required", default_required)),
                "license": str(model.get("license") or ""),
                "source": str(model.get("source") or ""),
                "upstream": str(model.get("upstream") or ""),
                "target_dir": str(model.get("target_dir") or name),
                "files": files,
            })
    return entries


def verify_entry(entry, check_hash=True, hash_cache=None):
    problems = []
    for item in entry.get("files") or []:
        path = item["full_path"]
        if not os.path.isfile(path):
            problems.append({"path": path, "reason": "missing", "detail": item["path"]})
            continue
        try:
            actual_size = os.path.getsize(path)
        except OSError as exc:
            problems.append({"path": path, "reason": "unreadable", "detail": str(exc)})
            continue
        expected_size = int(item.get("size") or 0)
        if expected_size and actual_size != expected_size:
            problems.append({
                "path": path, "reason": "size_mismatch",
                "detail": "expected %d, got %d" % (expected_size, actual_size),
            })
            continue
        if not check_hash:
            continue
        expected_hash = str(item.get("sha256") or "").lower()
        if not expected_hash:
            continue
        cache = hash_cache if hash_cache is not None else {}
        key = os.path.abspath(path)
        actual_hash = cache.get(key)
        if actual_hash is None:
            try:
                actual_hash = sha256_file(path)
            except OSError as exc:
                problems.append({"path": path, "reason": "unreadable", "detail": str(exc)})
                continue
            cache[key] = actual_hash
        if actual_hash.lower() != expected_hash:
            problems.append({
                "path": path, "reason": "sha256_mismatch",
                "detail": "expected %s, got %s" % (expected_hash, actual_hash),
            })
    status = "ok"
    if problems:
        if all(p["reason"] == "missing" for p in problems):
            status = "missing"
        else:
            status = "mismatch"
    return {"name": entry["name"], "status": status, "problems": problems}


def tree_lines(manifest=None):
    manifest = manifest or load_manifest()
    lines = [".", "`-- models/"]
    models = [(m, False) for m in manifest.get("models") or []] + [(m, True) for m in manifest.get("optional_models") or []]
    for ii, (item, optional) in enumerate(models):
        last_item = ii == len(models) - 1
        branch = "`-- " if last_item else "|-- "
        lines.append("    " + branch + str(item.get("target_dir") or item.get("name") or "") + "/" + (" (optional)" if optional else ""))
        child_prefix = "    " + ("    " if last_item else "|   ")
        files = item.get("files") or []
        for fi, file_item in enumerate(files):
            child_branch = "`-- " if fi == len(files) - 1 else "|-- "
            lines.append(
                child_prefix + child_branch + str(file_item.get("path") or "")
                + " (%s)" % human_size(file_item.get("size"))
            )
    return lines
