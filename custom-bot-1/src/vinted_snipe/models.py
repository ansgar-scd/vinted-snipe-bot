"""Domain models for Vinted items, filter outcomes, AI evaluations, and alerts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class VintedItem(BaseModel):
    """Normalized representation of a Vinted listing."""

    item_id: int
    title: str
    description: str = ""
    price_eur: float
    currency: str = "EUR"
    brand_id: int | None = None
    brand_title: str = ""
    size_title: str = ""
    status_id: int | None = None
    status_label: str = ""
    url: str
    photo_urls: list[str] = Field(default_factory=list)
    seller_id: int | None = None
    seller_login: str = ""
    seller_is_business: bool = False
    seller_item_count: int | None = None
    seller_country_code: str = ""
    seller_language_hint: str = ""
    created_at_ts: int | None = None

    @property
    def primary_photo_url(self) -> str | None:
        return self.photo_urls[0] if self.photo_urls else None


class LocalFilterResult(BaseModel):
    """Outcome of Stage 1 (0 EUR) local pre-filtering."""

    passed: bool
    reason: str = ""


class VisionPreCheckResult(BaseModel):
    """Outcome of Stage 2 (NVIDIA 3.5 VL): anti-reseller + vibe/fit gate."""

    is_private_seller: bool
    private_seller_reason: str
    vibe_score: int = Field(ge=1, le=10)
    disqualified_criteria: list[str] = Field(default_factory=list)
    vibe_summary: str
    detected_model_guess: str = ""
    extracted_measurements_cm: dict[str, float] = Field(default_factory=dict)
    missing_key_measurements: bool = True
    seller_language: Literal["DE", "FR", "IT", "NL"] = "DE"


class TavilyResearchResult(BaseModel):
    """Outcome of Stage 3a: Tavily web research for authenticity & market value."""

    brand_fake_markers: str = ""
    market_price_summary: str = ""
    sources: list[str] = Field(default_factory=list)


class FinalEvaluationResult(BaseModel):
    """Outcome of Stage 3b (NVIDIA 3.5 VL + Tavily): full evaluation & negotiation draft."""

    overall_score: int = Field(ge=1, le=10)
    vibe_score: int = Field(ge=1, le=10)
    is_private_seller: bool
    private_seller_summary: str
    fake_risk: Literal["low", "medium", "high"]
    fake_check_summary: str
    fit_compatible: bool
    fit_summary: str
    missing_measurements: bool
    estimated_market_value_eur: float | None = None
    suggested_lowball_eur: float
    price_summary: str
    seller_language: Literal["DE", "FR", "IT", "NL"] = "DE"
    negotiation_message: str
    vibe_summary: str


class SnipeAlert(BaseModel):
    """Final alert payload sent to Telegram."""

    item: VintedItem
    evaluation: FinalEvaluationResult
