from typing import Any
from fastapi import APIRouter, Body
from app.core.settings_store import load_settings, public_settings, save_settings

router = APIRouter()


@router.get("/settings")
async def get_settings() -> dict:
    return public_settings(load_settings())


@router.patch("/settings")
async def update_settings(patch: dict[str, Any] = Body(...)) -> dict:
    return public_settings(save_settings(patch))
