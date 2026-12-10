"""Tests for Vinted SSR catalog parsing, query building, and backoff logic."""

from vinted_snipe.config import FilterConfig, VintedConfig
from vinted_snipe.vinted_client import VintedClient


def test_parse_ssr_product_item():
    raw = {
        "id": 11152180032,
        "productItem": {
            "id": 11152180032,
            "title": "Diesel Zatiny Bootcut W33",
            "url": "/items/11152180032-diesel-zatiny",
            "price": {"amount": "32.00", "currencyCode": "EUR"},
            "user": {"id": 99, "isBusiness": False},
            "photos": [{"url": "https://images1.vinted.net/f800/1.webp"}],
            "itemBox": {"firstLine": "Diesel", "secondLine": "W33 · Very good"},
        },
    }
    item = VintedClient.parse_catalog_item(raw, base_url="https://www.vinted.de")
    assert item is not None
    assert item.item_id == 11152180032
    assert item.price_eur == 32.0
    assert item.brand_title == "Diesel"
    assert item.size_title == "W33"
    assert item.status_label == "Very good"
    assert item.seller_is_business is False
    assert item.url == "https://www.vinted.de/items/11152180032-diesel-zatiny"
    assert item.photo_urls == ["https://images1.vinted.net/f800/1.webp"]


def test_parse_legacy_catalog_item():
    raw = {
        "id": 555123,
        "title": "Levi's 517 Bootcut",
        "price": {"amount": "42.5", "currency_code": "EUR"},
        "brand_id": 10,
        "brand_title": "Levi's",
        "size_title": "W33 / L32",
        "status_id": 2,
        "status": "Sehr gut",
        "url": "/items/555123-levis-517",
        "photo": {"full_size_url": "https://images1.vinted.net/full.jpg"},
        "user": {"id": 99, "login": "max_mustermann", "country_iso_code": "de"},
    }
    item = VintedClient.parse_catalog_item(raw, base_url="https://www.vinted.de")
    assert item is not None
    assert item.item_id == 555123
    assert item.price_eur == 42.5
    assert item.brand_id == 10
    assert item.seller_country_code == "DE"


def test_backoff_respects_retry_after_and_cap():
    client = VintedClient(VintedConfig(max_backoff_seconds=120))
    client._consecutive_errors = 2
    wait = client.compute_backoff_seconds(retry_after_header="45")
    assert 45.0 <= wait <= 51.0

    capped = client.compute_backoff_seconds(retry_after_header="999")
    assert capped == 120.0


def test_build_catalog_params_includes_size_and_brand_ids():
    client = VintedClient(VintedConfig(catalog_ids=[257], size_ids=[208, 209]))
    flt = FilterConfig(brand_ids=[45, 161], max_price_eur=30.0, min_price_eur=5.0, allowed_status_ids=[6])
    params = client.build_catalog_params(page=1, filter_config=flt)
    assert ("order", "newest_first") in params
    assert ("catalog[]", "257") in params
    assert ("size_ids[]", "208") in params
    assert ("size_ids[]", "209") in params
    assert ("brand_ids[]", "45") in params
    assert ("brand_ids[]", "161") in params
    assert ("status_ids[]", "6") in params
    assert [v for k, v in params if k == "status_ids[]"] == ["6"]
    assert ("price_to", "30") in params
