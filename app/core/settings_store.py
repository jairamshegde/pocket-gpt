import copy
import json
import os
from pathlib import Path

SETTINGS_FILE = Path("settings.json")
MASK = "••••"

_cache: dict | None = None

DEFAULTS: dict = {
    "user": {
        "name": "Default User",
        "email": "user@local.host",
    },
    "system": {
        "system_prompt": "You are a helpful assistant.",
        "ollama": {
            "enabled": True,
            "base_url": "http://localhost:11434",
            "default_model": "gemma3:1b-it-fp16",
            "timeout": 120,
            "think": False,
        },
        "openai": {
            "enabled": False,
            "api_key": "",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o",
        },
        "anthropic": {
            "enabled": False,
            "api_key": "",
            "model": "claude-opus-4-6",
        },
        "custom_providers": [],
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_settings() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    if not SETTINGS_FILE.exists():
        _cache = DEFAULTS
    else:
        with SETTINGS_FILE.open() as f:
            data = json.load(f)
        _cache = _deep_merge(DEFAULTS, data)
    return _cache


def mask_key(key: str) -> str:
    if not key:
        return ""
    return MASK + key[-4:] if len(key) > 4 else MASK


def _key_holders(system: dict) -> list[dict]:
    """Provider dicts that carry an api_key: openai, anthropic, then each custom provider."""
    named = [system[name] for name in ("openai", "anthropic") if isinstance(system.get(name), dict)]
    return named + [p for p in system.get("custom_providers", []) if isinstance(p, dict)]


def public_settings(settings: dict) -> dict:
    """Copy of settings that is safe to send to the browser: keys masked."""
    result = copy.deepcopy(settings)
    for holder in _key_holders(result.get("system", {})):
        key = holder.get("api_key", "")
        holder["api_key"] = mask_key(key)
        holder["api_key_set"] = bool(key)
    return result


def _is_placeholder(key) -> bool:
    return not key or (isinstance(key, str) and key.startswith(MASK))


def _restore_keys(stored_system: dict, patch_system: dict) -> None:
    """Swap masked or empty incoming keys for the stored ones, in place."""
    for name in ("openai", "anthropic"):
        incoming = patch_system.get(name)
        if not isinstance(incoming, dict):
            continue
        incoming.pop("api_key_set", None)
        if "api_key" in incoming and _is_placeholder(incoming["api_key"]):
            incoming["api_key"] = stored_system.get(name, {}).get("api_key", "")
    # Custom providers can be removed or reordered in the UI, so a masked key is matched
    # to the stored key with the same mask (same position first), never by position alone.
    stored_providers = stored_system.get("custom_providers", [])
    stored_keys = [p.get("api_key", "") for p in stored_providers if isinstance(p, dict)]
    for i, provider in enumerate(patch_system.get("custom_providers") or []):
        if not isinstance(provider, dict):
            continue
        provider.pop("api_key_set", None)
        incoming = provider.get("api_key")
        if not _is_placeholder(incoming):
            continue
        matches = [
            j for j, key in enumerate(stored_keys) if key and incoming and mask_key(key) == incoming
        ]
        j = i if i in matches else (matches[0] if matches else None)
        provider["api_key"] = stored_keys[j] if j is not None else ""


def save_settings(patch: dict) -> dict:
    global _cache
    stored = load_settings()
    patch = copy.deepcopy(patch)
    if isinstance(patch.get("system"), dict):
        _restore_keys(stored["system"], patch["system"])
    merged = _deep_merge(stored, patch)
    fd = os.open(SETTINGS_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(merged, f, indent=2)
    os.chmod(SETTINGS_FILE, 0o600)
    _cache = merged
    return merged
