import copy
import json
import os
import stat

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core import settings_store
from app.core.settings_store import load_settings, mask_key, public_settings
from app.modules.settings.routes import router

STORED = {
    "system": {
        "openai": {"enabled": True, "api_key": "sk-openai-9999", "model": "gpt-4o"},
        "anthropic": {"enabled": False, "api_key": "sk-ant-8888"},
        "custom_providers": [{"name": "a", "api_key": "ck-7777", "base_url": "http://x", "model": "m"}],
    }
}


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(STORED))
    monkeypatch.setattr(settings_store, "SETTINGS_FILE", path)
    monkeypatch.setattr(settings_store, "_cache", None)
    return path


@pytest.fixture
def client(settings_file):
    app = FastAPI()
    app.include_router(router, prefix="/api")
    return TestClient(app)


def test_mask_key():
    assert mask_key("") == ""
    assert mask_key("sk-abcdef1234") == "••••1234"
    assert mask_key("abc") == "••••"


def test_public_settings_masks_all_keys_and_keeps_input(settings_file):
    stored = load_settings()
    before = copy.deepcopy(stored)
    pub = public_settings(stored)["system"]
    assert pub["openai"]["api_key"] == "••••9999"
    assert pub["anthropic"]["api_key"] == "••••8888"
    assert pub["custom_providers"][0]["api_key"] == "••••7777"
    assert pub["openai"]["api_key_set"] is True
    assert pub["custom_providers"][0]["api_key_set"] is True
    assert stored == before


def test_get_settings_never_returns_real_key(client):
    resp = client.get("/api/settings")
    assert resp.status_code == 200
    for secret in ("sk-openai-9999", "sk-ant-8888", "ck-7777"):
        assert secret not in resp.text


def test_patch_with_masked_key_keeps_stored_key(client):
    client.patch("/api/settings", json={"system": {"openai": {"api_key": "••••9999", "model": "gpt-x"}}})
    openai = load_settings()["system"]["openai"]
    assert openai["api_key"] == "sk-openai-9999"
    assert openai["model"] == "gpt-x"


def test_patch_with_empty_key_keeps_stored_key(client):
    client.patch("/api/settings", json={"system": {"openai": {"api_key": ""}}})
    assert load_settings()["system"]["openai"]["api_key"] == "sk-openai-9999"


def test_patch_with_new_key_replaces(client):
    resp = client.patch("/api/settings", json={"system": {"openai": {"api_key": "sk-new-0000"}}})
    assert load_settings()["system"]["openai"]["api_key"] == "sk-new-0000"
    assert resp.json()["system"]["openai"]["api_key"] == "••••0000"
    assert "sk-new-0000" not in resp.text


def test_custom_provider_masked_key_kept_by_index(client):
    client.patch(
        "/api/settings",
        json={"system": {"custom_providers": [
            {"name": "a2", "api_key": "••••7777"},
            {"name": "b", "api_key": "••••"},
        ]}},
    )
    providers = load_settings()["system"]["custom_providers"]
    assert providers[0]["api_key"] == "ck-7777"
    assert providers[0]["name"] == "a2"
    assert providers[1]["api_key"] == ""


def test_settings_file_is_owner_only(client, settings_file):
    os.chmod(settings_file, 0o644)
    client.patch("/api/settings", json={"system": {"openai": {"model": "gpt-y"}}})
    assert stat.S_IMODE(os.stat(settings_file).st_mode) == 0o600


def test_removing_first_custom_provider_does_not_shift_keys(client, settings_file):
    settings_file.write_text(json.dumps({"system": {"custom_providers": [
        {"name": "groq", "api_key": "gsk-AAAA1111", "base_url": "https://api.groq.com"},
        {"name": "other", "api_key": "oth-BBBB2222", "base_url": "https://other.example"},
    ]}}))
    settings_store._cache = None
    # UI removed "groq" and posts back the remaining card with its mask
    client.patch("/api/settings", json={"system": {"custom_providers": [
        {"name": "other", "api_key": "••••2222", "base_url": "https://other.example"},
    ]}})
    (provider,) = load_settings()["system"]["custom_providers"]
    assert provider["api_key"] == "oth-BBBB2222"
