"""Tests for Vinted catalog JSON parsing and backoff logic."""

from vinted_snipe.config import VintedConfig
from vinted_snipe.vinted_client import VintedClient


def test_parse_modern_catalog_item():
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
    assert item.url == "https://www.vinted.de/items/555123-levis-517"
    assert item.photo_urls == ["https://images1.vinted.net/full.jpg"]
    assert item.seller_country_code == "DE"


def test_backoff_respects_retry_after_and_cap():
    client = VintedClient(VintedConfig(max_backoff_seconds=120))
    client._consecutive_errors = 2
    wait = client.compute_backoff_seconds(retry_after_header="45")
    assert 45.0 <= wait <= 51.0

    capped = client.compute_backoff_seconds(retry_after_header="999")
    assert capped == 120.0


def test_fetch_newest_catalog_items_passes_size_ids():
    client = VintedClient(VintedConfig(catalog_ids=[257], size_ids=[208, 209, 1639]))
    captured: dict = {}

    def _fake_request(path, params=None, max_retries=3):
        captured["path"] = path
        captured["params"] = params
        return {"items": []}

    client._request_json = _fake_request  # type: ignore[method-assign]
    client.fetch_newest_catalog_items(page=1)
    assert captured["path"] == "/api/v2/catalog/items"
    assert captured["params"]["catalog_ids"] == "257"
    assert captured["params"]["size_ids"] == "208,209,1639"
    assert captured["params"]["order"] == "newest_first"
