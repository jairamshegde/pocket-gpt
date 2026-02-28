import json
from pathlib import Path

SETTINGS_FILE = Path("settings.json")

DEFAULTS: dict = {
    "user": {
        "name": "Default User",
        "email": "user@local.host",
    },
    "system": {
        "system_prompt": "You are a helpful assistant.",
        "ollama": {
            "base_url": "http://localhost:11434",
            "default_model": "gemma3:1b-it-fp16",
            "timeout": 120,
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
    if not SETTINGS_FILE.exists():
        return DEFAULTS
    with SETTINGS_FILE.open() as f:
        data = json.load(f)
    return _deep_merge(DEFAULTS, data)


def save_settings(patch: dict) -> dict:
    merged = _deep_merge(load_settings(), patch)
    with SETTINGS_FILE.open("w") as f:
        json.dump(merged, f, indent=2)
    return merged
