"""Persistent user settings (data/settings.json).

API keys are stored locally in plain text on this computer only; they are never
returned to the browser in full (only a masked hint).
"""
from __future__ import annotations

import copy
import json
import os
import threading
import urllib.error
import urllib.request

from .paths import SETTINGS_FILE, ensure_dirs

# Saved API endpoints. Every connection keeps its own base URL, key, last used model
# and the model list offered in the UI, so the user switches between vendors freely.
OPENAI_CONNECTIONS = [
    {"id": "zhipu", "label": "智谱 GLM", "base_url": "https://open.bigmodel.cn/api/paas/v4/",
     "env": "ZHIPUAI_API_KEY", "model": "glm-5.3-flash", "models": ["glm-5.3-flash", "glm-5.3-flashx"]},
    {"id": "openai", "label": "OpenAI 官方", "base_url": "https://api.openai.com/v1",
     "env": "OPENAI_API_KEY",
     "models": ["gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-astra", "gpt-4o", "gpt-4o-mini"]},
    {"id": "dashscope", "label": "阿里云百炼（通义千问）",
     "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
     "env": "DASHSCOPE_API_KEY",
     "models": ["deepseek-v4.1-flash-1214", "deepseek-v4.1-flash-1017", "deepseek-v4.1-flash",
               "qwen3-vl-plus", "qwen3.7-max", "qwen3.7-plus", "qwen3.5-plus", "qwen-vl-ocr"]},
    {"id": "deepseek", "label": "DeepSeek", "base_url": "https://api.deepseek.com",
     "env": "DEEPSEEK_API_KEY", "models": ["deepseek-chat", "deepseek-reasoner"]},
    {"id": "custom", "label": "自定义 / 公司内网模型", "base_url": "", "env": "", "models": []},
]

DEFAULTS: dict = {
    "ai": {
        # the only one: any OpenAI-compatible endpoint
        "provider": "openai",
        # which saved endpoint is active; its base URL / model / key are copied into the fields below
        "openai_connection": "",
        "openai_base_url": "",
        "openai_api_key": "",
        "openai_model": "",
        # saved endpoints: id -> {label, base_url, api_key, model, models[]}
        "connections": {},
        # send the rendered page of a scanned sheet to an OpenAI-compatible endpoint (needs a vision model)
        "openai_vision": False,
        # let a hybrid-reasoning model think before answering (its chain of thought is billed as output)
        "openai_thinking": False,
    },
    "am12": {
        # simulate | live
        "mode": "simulate",
        "window_title": "AVEVA",
        "macro_dir": "C:\\AI2D3D\\macros",
        "export_rvm": False,
        "test_site": "",
        "test_zone": "",
    },
    "validation": {"repair_rounds": 1, "dimension_tolerance_mm": 0.001},
    "cad": {
        "oda_converter": "",
    },
    "prep": {
        # deterministic sheet preprocessing before the model is asked (core/prep.py)
        "enabled": True,
        # step 0: turn a sheet that is not upright before anything is measured on it
        "straighten": True,
        # read the printed annotations with a vision model and cross-check every value
        # against the distance measured on the sheet (core/prep_vision.py); the geometry
        # itself never comes from a model
        "vision_read": True,
    },
    "defaults": {
        "site": "SITE-2D3D",
        "zone": "ZONE-2D3D",
    },
}

_SECRET_KEYS = {("ai", "openai_api_key")}
_lock = threading.Lock()


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        elif k in out:
            out[k] = v
    return out


def _merge_connections(base: dict, override: dict) -> dict:
    """Merge saved endpoints field by field; a masked key keeps the stored one."""
    out = copy.deepcopy(base)
    for cid, cfg in (override or {}).items():
        if not isinstance(cfg, dict):
            continue
        tgt = out.setdefault(cid, {})
        for key, value in cfg.items():
            if key == "api_key" and (value is None or str(value).startswith("••")):
                continue
            tgt[key] = value
    return out


def _sync_active_connection(ai: dict) -> None:
    """Copy the active connection into the flat fields the engine reads."""
    conns = ai.get("connections") or {}
    cfg = conns.get(ai.get("openai_connection") or "")
    if not isinstance(cfg, dict):
        return
    ai["openai_base_url"] = cfg.get("base_url") or ""
    ai["openai_model"] = cfg.get("model") or ""
    ai["openai_api_key"] = cfg.get("api_key") or ""


def load() -> dict:
    ensure_dirs()
    with _lock:
        if SETTINGS_FILE.exists():
            try:
                data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        else:
            data = {}
    merged = _merge(DEFAULTS, data)
    merged["ai"]["provider"] = "openai"             # older settings may still name the offline mode
    stored = (data.get("ai") or {}).get("connections")
    if isinstance(stored, dict):
        merged["ai"]["connections"] = stored
    return merged


def save(new_values: dict) -> dict:
    """Merge *new_values* into the stored settings.

    Secret fields sent as None or as the masked placeholder keep their stored value;
    an empty string clears them.
    """
    current = load()
    for section, values in (new_values or {}).items():
        if section not in current or not isinstance(values, dict):
            continue
        for key, value in values.items():
            if key == "connections":
                current[section]["connections"] = _merge_connections(
                    current[section].get("connections") or {}, value)
                continue
            if key not in current[section]:
                continue
            if (section, key) in _SECRET_KEYS and (value is None or str(value).startswith("••")):
                continue
            current[section][key] = value
    # the active connection is the source of truth for the flat fields the engine uses
    _sync_active_connection(current["ai"])
    ensure_dirs()
    with _lock:
        SETTINGS_FILE.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current


def _mask(secret: str) -> str:
    if not secret:
        return ""
    return "••••••••" + secret[-4:]


def import_env(connection_id: str) -> dict:
    """Copy the API key from the machine's environment variable into a saved endpoint."""
    meta = next((c for c in OPENAI_CONNECTIONS if c["id"] == connection_id), None)
    if meta is None:
        raise ValueError("未知的接口配置")
    if not meta.get("env"):
        raise ValueError("该配置没有对应的环境变量，请手动填写 API Key")
    key = os.environ.get(meta["env"], "")
    if not key:
        raise ValueError(f"本机环境变量 {meta['env']} 未设置")
    save({"ai": {"connections": {connection_id: {
        "label": meta["label"], "base_url": meta["base_url"], "api_key": key}}}})
    return {"connection_id": connection_id, "label": meta["label"],
            "base_url": meta["base_url"], "source": meta["env"]}


def fetch_models(base_url: str, api_key: str = "") -> list[str]:
    """Ask the endpoint which models it serves (the list is shown in the UI)."""
    url = base_url.rstrip("/") + "/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ValueError(f"接口返回 {exc.code}，请检查地址与 API Key") from exc
    except Exception as exc:
        raise ValueError(f"无法连接接口：{exc}") from exc
    ids = {m.get("id", "") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")}
    return sorted(ids)


def public_view(settings: dict | None = None) -> dict:
    """Settings safe to send to the browser (keys masked)."""
    s = copy.deepcopy(settings or load())
    for section, key in _SECRET_KEYS:
        s[section][key] = _mask(s[section][key])
    for cfg in (s["ai"].get("connections") or {}).values():
        if isinstance(cfg, dict):
            cfg["api_key"] = _mask(cfg.get("api_key") or "")
    s["_options"] = {"openai_connections": OPENAI_CONNECTIONS}
    return s
