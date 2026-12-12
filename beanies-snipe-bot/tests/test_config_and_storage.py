"""Tests for config loading and SQLite storage deduplication/caching."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from vinted_snipe.config import ScheduleConfig, load_config
from vinted_snipe.main import is_within_active_window
from vinted_snipe.storage import SnipeStorage


def test_active_window_schedule():
    sched = ScheduleConfig(timezone="Europe/Berlin", active_start_hour=12, active_end_hour=22)
    tz = ZoneInfo("Europe/Berlin")
    assert is_within_active_window(sched, datetime(2026, 12, 9, 11, 59, tzinfo=tz)) is False
    assert is_within_active_window(sched, datetime(2026, 12, 9, 12, 0, tzinfo=tz)) is True
    assert is_within_active_window(sched, datetime(2026, 12, 9, 21, 59, tzinfo=tz)) is True
    assert is_within_active_window(sched, datetime(2026, 12, 9, 22, 0, tzinfo=tz)) is False
    assert is_within_active_window(ScheduleConfig(), datetime(2026, 12, 9, 3, 0, tzinfo=tz)) is True


def test_load_default_config_yaml():
    cfg = load_config(Path("config.yaml"))
    assert cfg.bot.item_type == "Beanie / Strickmütze"
    assert cfg.vinted.catalog_ids == [2934, 2964]
    assert cfg.vinted.size_ids == []
    assert 13197 in cfg.filters.brand_ids  # Oakley
    assert 11469 in cfg.filters.brand_ids  # Burton
    assert 518 in cfg.filters.brand_ids    # DC Shoes
    assert cfg.filters.max_price_eur > 0
    assert "umschlaglos" in cfg.prompts.vibe_and_fit_criteria
    assert cfg.pricing.target_price_min_eur > 0
    assert cfg.pricing.target_price_max_eur >= cfg.pricing.target_price_min_eur
    assert cfg.ai.min_alert_score >= 1


def test_storage_deduplication_and_brand_cache(tmp_path: Path):
    db_path = tmp_path / "test.db"
    store = SnipeStorage(db_path)
    try:
        assert not store.is_seen(12345)
        store.mark_seen(
            12345,
            stage="alerted",
            decision="sent",
            score=9,
            title="Oakley Script Beanie",
            brand="Oakley",
            price_eur=18.0,
        )
        assert store.is_seen(12345)
        assert store.count_seen() == 1

        assert store.get_brand_fake_markers("Oakley") is None
        store.set_brand_fake_markers("Oakley", "Check inner knit density and woven care label.")
        cached = store.get_brand_fake_markers("oakley", max_age_days=30)
        assert cached is not None
        assert "woven" in cached
    finally:
        store.close()
