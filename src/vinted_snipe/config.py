"""Configuration loading from config.yaml and environment variables (.env / GitHub Secrets)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class VintedConfig(BaseModel):
    domain: str = "de"
    catalog_ids: list[int] = Field(default_factory=lambda: [257])
    size_ids: list[int] = Field(default_factory=list)
    per_page: int = 96
    poll_interval_seconds: int = 60
    poll_jitter_seconds: int = 25
    session_max_age_minutes: int = 35
    impersonate: str = "chrome"
    max_backoff_seconds: int = 600
    fetch_item_details: bool = True
    detail_delay_min_seconds: float = 1.2
    detail_delay_max_seconds: float = 3.0


class FilterConfig(BaseModel):
    brand_ids: list[int] = Field(default_factory=list)
    brand_names: list[str] = Field(default_factory=list)
    max_price_eur: float = 55.0
    min_price_eur: float = 5.0
    allowed_status_ids: list[int] = Field(default_factory=lambda: [6])
    allowed_status_labels: list[str] = Field(
        default_factory=lambda: [
            "new with tags",
            "neu mit etikett",
            "neuf avec étiquette",
            "nuovo con cartellino",
            "nieuw met prijskaartje",
        ]
    )
    blacklist_keywords: list[str] = Field(default_factory=list)
    max_seller_item_count: int = 150


class MeasurementsConfig(BaseModel):
    waist_cm: float = 42.0
    front_rise_cm: float = 28.0
    hip_cm: float = 53.0
    thigh_cm: float = 29.0
    outseam_cm: float = 110.0
    knee_cm: float = 22.0
    inseam_cm: float = 80.0
    hem_cm: float = 23.0
    tolerance_cm: float = 2.5


class PricingConfig(BaseModel):
    target_price_min_eur: float = 25.0
    target_price_max_eur: float = 35.0


class AIConfig(BaseModel):
    primary_provider: str = "nvidia"  # "nvidia" or "groq"
    max_images_per_item: int = 5
    min_vibe_score_for_research: int = 7
    min_alert_score: int = 8
    max_ai_calls_per_cycle: int = 4
    ai_call_delay_seconds: float = 4.0
    ai_rate_limit_cooldown_seconds: int = 120
    fallback_models: list[str] = Field(
        default_factory=lambda: ["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"]
    )
    groq_fallback_models: list[str] = Field(default_factory=list)
    brand_fake_cache_days: int = 30


class StorageConfig(BaseModel):
    sqlite_path: str = "data/vinted_snipe.db"


class ScheduleConfig(BaseModel):
    timezone: str = "Europe/Berlin"
    active_start_hour: int | None = None
    active_end_hour: int | None = None


class SecretsConfig(BaseModel):
    nvidia_api_key: str = ""
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    tavily_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    vinted_proxy_url: str | None = None
    log_level: str = "INFO"


class AppConfig(BaseModel):
    vinted: VintedConfig = Field(default_factory=VintedConfig)
    filters: FilterConfig = Field(default_factory=FilterConfig)
    measurements: MeasurementsConfig = Field(default_factory=MeasurementsConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    secrets: SecretsConfig = Field(default_factory=SecretsConfig)


def load_config(config_path: str | Path = "config.yaml", env_path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration and merge secrets from environment/.env."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    path = Path(config_path)
    raw_data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw_data = yaml.safe_load(fh) or {}

    proxy = os.getenv("VINTED_PROXY_URL", "").strip() or None
    secrets = SecretsConfig(
        nvidia_api_key=os.getenv("NVIDIA_API_KEY", "").strip(),
        nvidia_model=os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b").strip(),
        nvidia_base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip(),
        groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        vinted_proxy_url=proxy,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )

    raw_data["secrets"] = secrets.model_dump()
    return AppConfig.model_validate(raw_data)
