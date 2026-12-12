"""Configuration loading from config.yaml and environment variables (.env / GitHub Secrets)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class BotConfig(BaseModel):
    name: str = "Vinted Beanies Snipe Bot"
    item_type: str = "Beanie / Strickmütze"
    telegram_fallback_label: str = "Beanie"
    tavily_item_keyword: str = "beanie"
    tavily_legit_check_suffix: str = "legit check how to spot fake tags embroidery knit"


class VintedConfig(BaseModel):
    domain: str = "de"
    catalog_ids: list[int] = Field(default_factory=lambda: [2934, 2964])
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
    max_price_eur: float = 35.0
    min_price_eur: float = 3.0
    allowed_status_ids: list[int] = Field(default_factory=lambda: [6, 1, 2])
    allowed_status_labels: list[str] = Field(
        default_factory=lambda: [
            "new with tags",
            "neu mit etikett",
            "neuf avec étiquette",
            "nuovo con cartellino",
            "nieuw met prijskaartje",
            "new without tags",
            "neu ohne etikett",
            "neuf sans étiquette",
            "nuovo senza cartellino",
            "nieuw zonder prijskaartje",
            "very good",
            "sehr gut",
            "très bon état",
            "ottimo",
            "heel goed",
        ]
    )
    blacklist_keywords: list[str] = Field(default_factory=list)
    max_seller_item_count: int = 50


class MeasurementsConfig(BaseModel):
    enabled: bool = False
    targets: dict[str, float] = Field(default_factory=dict)
    tolerance_cm: float = 2.0


class PricingConfig(BaseModel):
    target_price_min_eur: float = 5.0
    target_price_max_eur: float = 25.0


class PromptsConfig(BaseModel):
    system_role: str = ""
    vibe_and_fit_criteria: str = ""
    authenticity_criteria: str = ""
    private_seller_criteria: str = ""
    model_guess_example: str = "z. B. 'Oakley Script Beanie' oder 'Burton Waffle Beanie'"
    missing_measurements_question: str = (
        "Wenn Größe oder Passform unklar sind, frage kurz und höflich nach Höhe & Breite flach gemessen (oder ob One-Size für Erwachsene)."
    )
    overall_score_hint: str = (
        "echter Privatverkäufer + starker gesuchter 90s/Y2K-Beanie-Vibe ohne Ausschlusskriterien + kein Fake-Risiko + plausible Passform + gutes Preis-Potenzial"
    )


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
    brand_fake_cache_days: int = 365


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
    bot: BotConfig = Field(default_factory=BotConfig)
    vinted: VintedConfig = Field(default_factory=VintedConfig)
    filters: FilterConfig = Field(default_factory=FilterConfig)
    measurements: MeasurementsConfig = Field(default_factory=MeasurementsConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    prompts: PromptsConfig = Field(default_factory=PromptsConfig)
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
