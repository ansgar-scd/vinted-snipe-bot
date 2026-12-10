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
    assert cfg.vinted.catalog_ids == [257]
    assert cfg.vinted.size_ids == [208, 209, 1639, 1640, 1641, 1642]
    assert cfg.filters.allowed_status_ids == [6]
    assert cfg.filters.max_price_eur > 0
    assert cfg.measurements.waist_cm == 42.0
    assert cfg.measurements.front_rise_cm == 28.0
    assert cfg.measurements.hip_cm == 53.0
    assert cfg.measurements.thigh_cm == 29.0
    assert cfg.measurements.outseam_cm == 110.0
    assert cfg.measurements.knee_cm == 22.0
    assert cfg.measurements.inseam_cm == 80.0
    assert cfg.measurements.hem_cm == 23.0
    assert cfg.pricing.target_price_min_eur > 0
    assert cfg.pricing.target_price_max_eur >= cfg.pricing.target_price_min_eur
    assert cfg.ai.min_alert_score >= 1


def test_storage_deduplication_and_brand_cache(tmp_path: Path):
    db_path = tmp_path / "test.db"
    store = SnipeStorage(db_path)
    try:
        assert not store.is_seen(12345)
        store.mark_seen(12345, stage="alerted", decision="sent", score=9, title="Diesel Zatiny", brand="Diesel", price_eur=32.0)
        assert store.is_seen(12345)
        assert store.count_seen() == 1

        assert store.get_brand_fake_markers("Diesel") is None
        store.set_brand_fake_markers("Diesel", "Check micro-stitching on watch pocket and inner RFID tag.")
        cached = store.get_brand_fake_markers("diesel", max_age_days=30)
        assert cached is not None
        assert "RFID" in cached
    finally:
        store.close()
