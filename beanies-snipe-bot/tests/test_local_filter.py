"""Tests for Stage 1 (0 EUR) local pre-filter."""

from vinted_snipe.config import FilterConfig
from vinted_snipe.local_filter import LocalFilter
from vinted_snipe.models import VintedItem


def _make_item(**overrides) -> VintedItem:
    defaults = {
        "item_id": 1001,
        "title": "Oakley Script Beanie One Size",
        "description": "Guter getragener Zustand, Feinstrick.",
        "price_eur": 25.0,
        "currency": "EUR",
        "brand_id": 45,
        "brand_title": "Diesel",
        "size_title": "W33",
        "status_id": 6,
        "status_label": "New with tags",
        "url": "https://www.vinted.de/items/1001",
        "photo_urls": ["https://images.vinted.net/1.jpg"],
        "seller_item_count": 12,
    }
    defaults.update(overrides)
    return VintedItem(**defaults)


def test_local_filter_passes_valid_item():
    flt = LocalFilter(FilterConfig(brand_ids=[45, 10], max_price_eur=55.0, blacklist_keywords=["loch", "trou", "fake"]))
    res = flt.evaluate(_make_item())
    assert res.passed is True


def test_local_filter_rejects_unlisted_brand():
    flt = LocalFilter(FilterConfig(brand_ids=[45, 10], max_price_eur=55.0))
    res = flt.evaluate(_make_item(brand_id=999, brand_title="Zara"))
    assert res.passed is False
    assert "brand_not_whitelisted" in res.reason


def test_local_filter_rejects_high_price():
    flt = LocalFilter(FilterConfig(brand_ids=[45], max_price_eur=55.0))
    res = flt.evaluate(_make_item(price_eur=65.0))
    assert res.passed is False
    assert "price_too_high" in res.reason


def test_local_filter_rejects_bad_condition():
    flt = LocalFilter(
        FilterConfig(
            brand_ids=[45],
            allowed_status_ids=[6],
            allowed_status_labels=["new with tags", "neu mit etikett"],
        )
    )
    assert flt.evaluate(_make_item(status_id=6, status_label="New with tags")).passed is True
    assert flt.evaluate(_make_item(status_id=None, status_label="Neu mit Etikett")).passed is True

    # New without tags (1), Very good (2), Good (3) MUST all be rejected when only [6] is allowed
    for sid, label in [(1, "Neu ohne Etikett"), (2, "Very good"), (None, "Sehr gut"), (3, "Gut")]:
        res = flt.evaluate(_make_item(status_id=sid, status_label=label))
        assert res.passed is False
        assert "condition_rejected" in res.reason


def test_local_filter_multilingual_blacklist_word_boundary():
    flt = LocalFilter(
        FilterConfig(
            brand_ids=[45],
            blacklist_keywords=["loch", "trou", "macchia", "gat", "fake", "gekürzt"],
        )
    )
    # "trousers" must NOT trigger "trou" and "alligator" must NOT trigger "gat"
    ok_item = _make_item(title="Vintage Denim Trousers", description="Alligator patch on pocket")
    assert flt.evaluate(ok_item).passed is True

    # French defect "trou" MUST be rejected
    fr_defect = _make_item(description="Petit trou au genou")
    res_fr = flt.evaluate(fr_defect)
    assert res_fr.passed is False
    assert res_fr.reason == "blacklist_keyword:trou"

    # Italian defect "macchia" MUST be rejected
    it_defect = _make_item(description="Piccola macchia sul davanti")
    assert flt.evaluate(it_defect).passed is False

    # German "gekürzt" MUST be rejected
    de_defect = _make_item(description="Hose wurde unten gekürzt")
    assert flt.evaluate(de_defect).passed is False


def test_local_filter_rejects_high_volume_reseller():
    flt = LocalFilter(FilterConfig(brand_ids=[45], max_seller_item_count=150))
    res = flt.evaluate(_make_item(seller_item_count=420))
    assert res.passed is False
    assert "seller_item_count_reseller" in res.reason
