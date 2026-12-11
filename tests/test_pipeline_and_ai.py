"""Tests for NVIDIA VL JSON extraction, Telegram formatting, and full 4-stage pipeline."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from openai import RateLimitError

from vinted_snipe.ai_analyzer import AITransientError, NvidiaVLAnalyzer, extract_json_object
from vinted_snipe.config import AIConfig, AppConfig, FilterConfig, SecretsConfig
from vinted_snipe.local_filter import LocalFilter
from vinted_snipe.main import SnipePipeline
from vinted_snipe.models import (
    FinalEvaluationResult,
    SnipeAlert,
    TavilyResearchResult,
    VintedItem,
    VisionPreCheckResult,
)
from vinted_snipe.storage import SnipeStorage
from vinted_snipe.telegram_bot import TelegramNotifier


def test_extract_json_object_with_think_tags_and_fences():
    raw = """<think>Analyzing denim wash and hem width...</think>
```json
{
  "is_private_seller": true,
  "vibe_score": 9
}
```"""
    parsed = extract_json_object(raw)
    assert parsed["is_private_seller"] is True
    assert parsed["vibe_score"] == 9


def test_telegram_caption_formatting_and_escaping():
    item = VintedItem(
        item_id=777,
        title="Diesel Zatiny <W33> & Bootcut",
        price_eur=40.0,
        brand_id=45,
        brand_title="Diesel",
        size_title="W33",
        url="https://www.vinted.de/items/777",
        photo_urls=["https://img.vinted.net/777.jpg"],
    )
    ev = FinalEvaluationResult(
        overall_score=9,
        vibe_score=9,
        is_private_seller=True,
        private_seller_summary="Handyfoto auf Bett, eindeutig privat.",
        fake_risk="low",
        fake_check_summary="Parallele Doppelsteppnähte & saubere Knopfprägung.",
        fit_compatible=True,
        fit_summary="W33 bei Diesel Zatiny entspricht ca. 42 cm Bund & 23 cm Saum.",
        missing_measurements=True,
        estimated_market_value_eur=75.0,
        suggested_lowball_eur=26.0,
        price_summary="Gutes Deal-Potenzial deutlich unter Marktpreis.",
        seller_language="FR",
        negotiation_message="Salut ! Super jean, est-ce que 26 € te conviendrait ? Tu pourrais juste me donner la largeur à la taille et en bas de jambe ?",
        vibe_summary="Perfekte 2000er Bootcut-Silhouette mit Whiskering & Dirty Wash.",
    )
    notifier = TelegramNotifier(bot_token="fake", chat_id="123")
    caption = notifier.format_caption(SnipeAlert(item=item, evaluation=ev))
    assert "SNIPE 9/10" in caption
    assert "26 €" in caption
    assert "<pre>" in caption
    assert len(caption) <= 1024


def test_full_pipeline_funnels_items_and_deduplicates(tmp_path: Path):
    cfg = AppConfig(
        filters=FilterConfig(brand_ids=[45], max_price_eur=55.0, blacklist_keywords=["fake", "loch"]),
        ai=AIConfig(ai_call_delay_seconds=0.0),
    )
    storage = SnipeStorage(tmp_path / "pipe.db")

    good_item = VintedItem(
        item_id=1,
        title="Diesel Zatiny Bootcut",
        price_eur=39.0,
        brand_id=45,
        brand_title="Diesel",
        size_title="W33",
        status_id=6,
        status_label="Neu mit Etikett",
        url="https://www.vinted.de/items/1",
        photo_urls=["https://img.vinted.net/1.jpg"],
    )
    reseller_item = VintedItem(
        item_id=2,
        title="Diesel Archive Y2K",
        price_eur=45.0,
        brand_id=45,
        brand_title="Diesel",
        size_title="W33",
        status_id=6,
        status_label="Neu mit Etikett",
        url="https://www.vinted.de/items/2",
        photo_urls=["https://img.vinted.net/2.jpg"],
    )
    cheap_wrong_brand = VintedItem(
        item_id=3,
        title="H&M Jeans",
        price_eur=15.0,
        brand_id=999,
        brand_title="H&M",
        size_title="W33",
        status_id=6,
        status_label="Neu mit Etikett",
        url="https://www.vinted.de/items/3",
        photo_urls=["https://img.vinted.net/3.jpg"],
    )

    fake_vinted = SimpleNamespace(
        fetch_newest_catalog_items=lambda page=1, filter_config=None: [good_item, reseller_item, cheap_wrong_brand],
        enrich_item_details=lambda item: item,
    )

    tavily_calls: list[int] = []

    def _precheck(item: VintedItem) -> VisionPreCheckResult:
        if item.item_id == 2:
            return VisionPreCheckResult(
                is_private_seller=False,
                private_seller_reason="Professionelles Flatlay auf Betonboden.",
                vibe_score=8,
                vibe_summary="Guter Vibe aber Reseller.",
                seller_language="DE",
            )
        return VisionPreCheckResult(
            is_private_seller=True,
            private_seller_reason="Normales Handyfoto auf Holzboden.",
            vibe_score=9,
            vibe_summary="Starker 2000er Bootcut mit Whiskering.",
            detected_model_guess="Diesel Zatiny",
            seller_language="DE",
        )

    def _final(item: VintedItem, pre: VisionPreCheckResult, res: TavilyResearchResult) -> FinalEvaluationResult:
        return FinalEvaluationResult(
            overall_score=9,
            vibe_score=9,
            is_private_seller=True,
            private_seller_summary=pre.private_seller_reason,
            fake_risk="low",
            fake_check_summary="Original-Details stimmig.",
            fit_compatible=True,
            fit_summary="Passt zu 42 cm Bund / 23 cm Saum.",
            missing_measurements=True,
            estimated_market_value_eur=70.0,
            suggested_lowball_eur=25.0,
            price_summary="Super Deal.",
            seller_language="DE",
            negotiation_message="Hey, wären 25 € ok? Kannst du kurz Bundweite & Saumweite messen?",
            vibe_summary=pre.vibe_summary,
        )

    fake_analyzer = SimpleNamespace(precheck_item=_precheck, final_evaluate_item=_final)
    fake_researcher = SimpleNamespace(
        research_item=lambda item, model_guess="": (
            tavily_calls.append(item.item_id) or TavilyResearchResult(brand_fake_markers="OK", market_price_summary="70 EUR")
        )
    )
    sent_alerts: list[SnipeAlert] = []
    fake_notifier = SimpleNamespace(
        send_alert=lambda alert: (sent_alerts.append(alert) or True),
        format_caption=lambda alert: "caption",
    )

    pipeline = SnipePipeline(
        config=cfg,
        vinted=fake_vinted,
        storage=storage,
        local_filter=LocalFilter(cfg.filters),
        analyzer=fake_analyzer,
        researcher=fake_researcher,
        notifier=fake_notifier,
    )

    try:
        stats1 = pipeline.run_cycle()
        assert stats1.fetched == 3
        assert stats1.rejected_local == 1
        assert stats1.rejected_precheck == 1
        assert stats1.alerted == 1
        # Tavily must ONLY have been called for item 1, NOT for the rejected reseller (item 2)!
        assert tavily_calls == [1]
        assert len(sent_alerts) == 1
        assert sent_alerts[0].item.item_id == 1

        # Second cycle: all 3 items must be skipped via SQLite deduplication!
        stats2 = pipeline.run_cycle()
        assert stats2.skipped_seen == 3
        assert stats2.alerted == 0
    finally:
        storage.close()


def test_pipeline_aborts_cycle_on_ai_transient_error_without_marking_seen(tmp_path: Path):
    cfg = AppConfig(
        filters=FilterConfig(brand_ids=[45], max_price_eur=55.0),
        ai=AIConfig(ai_call_delay_seconds=0.0),
    )
    storage = SnipeStorage(tmp_path / "transient.db")
    item = VintedItem(
        item_id=42,
        title="Diesel Bootcut",
        price_eur=30.0,
        brand_id=45,
        brand_title="Diesel",
        size_title="W33",
        status_id=6,
        status_label="New with tags",
        url="https://www.vinted.de/items/42",
        photo_urls=["https://img.vinted.net/42.jpg"],
    )
    fake_vinted = SimpleNamespace(
        fetch_newest_catalog_items=lambda page=1, filter_config=None: [item],
        enrich_item_details=lambda it: it,
    )

    def _raise_transient(_it):
        raise AITransientError("429 Too Many Requests")

    fake_analyzer = SimpleNamespace(precheck_item=_raise_transient, final_evaluate_item=None)
    pipeline = SnipePipeline(
        config=cfg,
        vinted=fake_vinted,
        storage=storage,
        local_filter=LocalFilter(cfg.filters),
        analyzer=fake_analyzer,
        researcher=None,
        notifier=None,
    )
    try:
        with pytest.raises(AITransientError):
            pipeline.run_cycle()
        assert not storage.is_seen(42)
    finally:
        storage.close()


def test_analyzer_falls_back_from_nvidia_to_groq_with_3_image_cap():
    import httpx

    cfg = AppConfig(
        ai=AIConfig(primary_provider="nvidia", max_images_per_item=5, fallback_models=[]),
        secrets=SecretsConfig(nvidia_api_key="nv-test", groq_api_key="gsk-test", groq_model="qwen/qwen3.8-27b"),
    )

    def _fail_429(**_kwargs):
        req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
        resp = httpx.Response(429, request=req)
        raise RateLimitError("Too Many Requests", response=resp, body=None)

    groq_calls: list[dict] = []

    def _groq_ok(**kwargs):
        groq_calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
        )

    nv_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fail_429)))
    gq_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_groq_ok)))

    analyzer = NvidiaVLAnalyzer(cfg, client=nv_client, groq_client=gq_client)
    out = analyzer._call_vision_model(
        prompt="test",
        image_urls=[f"https://img/{i}.jpg" for i in range(5)],
        max_tokens=100,
    )
    assert out == '{"ok": true}'
    assert len(groq_calls) == 1
    assert groq_calls[0]["model"] == "qwen/qwen3.8-27b"
    assert "extra_body" not in groq_calls[0]
    # 2 images + 1 text block = 3 content parts (stays under Groq 7k ITPM free-tier cap)
    assert len(groq_calls[0]["messages"][1]["content"]) == 3
