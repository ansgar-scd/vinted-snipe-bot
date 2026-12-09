"""Lightweight, browser-free Vinted JSON API client using curl_cffi TLS fingerprinting."""

from __future__ import annotations

import logging
import random
import time
from typing import Any

from curl_cffi import requests as cffi_requests

from vinted_snipe.config import VintedConfig
from vinted_snipe.models import VintedItem

logger = logging.getLogger(__name__)


class VintedRateLimitError(RuntimeError):
    """Raised when Vinted returns 429 or repeated 401/403 blocks."""


class VintedClient:
    """Direct JSON client for Vinted's internal catalog & item endpoints.

    Uses curl_cffi browser TLS impersonation, cookie/session recycling,
    and clean exponential backoff on 401/403/429 responses.
    """

    def __init__(self, config: VintedConfig, proxy_url: str | None = None) -> None:
        self.config = config
        self.base_url = f"https://www.vinted.{config.domain}"
        self.proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
        self._session: cffi_requests.Session | None = None
        self._session_created_at: float = 0.0
        self._consecutive_errors: int = 0

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "de-DE,de;q=0.9,en-US;q=0.8,en;q=0.7",
            "Referer": f"{self.base_url}/catalog",
            "Origin": self.base_url,
        }

    def _session_expired(self) -> bool:
        if self._session is None:
            return True
        age_seconds = time.monotonic() - self._session_created_at
        return age_seconds >= self.config.session_max_age_minutes * 60

    def refresh_session(self) -> None:
        """Create a fresh curl_cffi session and harvest anonymous web cookies."""
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                logger.debug("Ignoring error while closing previous Vinted session")

        logger.info("Initializing fresh Vinted session (%s, impersonate=%s)", self.base_url, self.config.impersonate)
        session = cffi_requests.Session(impersonate=self.config.impersonate)
        if self.proxies:
            session.proxies = self.proxies

        resp = session.get(
            f"{self.base_url}/",
            headers={
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "de-DE,de;q=0.9,en-US;q=0.8,en;q=0.7",
            },
            timeout=20,
        )
        if resp.status_code >= 400:
            logger.warning("Vinted homepage handshake returned HTTP %s", resp.status_code)

        self._session = session
        self._session_created_at = time.monotonic()

    def _ensure_session(self) -> cffi_requests.Session:
        if self._session_expired():
            self.refresh_session()
        assert self._session is not None
        return self._session

    def compute_backoff_seconds(self, retry_after_header: str | None = None) -> float:
        """Compute exponential backoff with jitter, respecting Retry-After if present."""
        if retry_after_header:
            try:
                parsed = float(retry_after_header)
                if parsed > 0:
                    return min(parsed + random.uniform(1.0, 5.0), float(self.config.max_backoff_seconds))
            except ValueError:
                pass
        base = min(15.0 * (2 ** max(0, self._consecutive_errors - 1)), float(self.config.max_backoff_seconds))
        jitter = random.uniform(0.0, min(15.0, base * 0.25))
        return min(base + jitter, float(self.config.max_backoff_seconds))

    def _request_json(self, path: str, params: dict[str, Any] | None = None, max_retries: int = 3) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_status: int | None = None

        for attempt in range(1, max_retries + 1):
            session = self._ensure_session()
            try:
                resp = session.get(url, params=params, headers=self._headers(), timeout=20)
            except Exception as exc:
                self._consecutive_errors += 1
                backoff = self.compute_backoff_seconds()
                logger.warning(
                    "Vinted network error on %s (attempt %d/%d): %s — backing off %.1fs",
                    path,
                    attempt,
                    max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                self.refresh_session()
                continue

            last_status = resp.status_code
            if resp.status_code == 200:
                self._consecutive_errors = 0
                return resp.json()

            if resp.status_code in (401, 403, 429):
                self._consecutive_errors += 1
                backoff = self.compute_backoff_seconds(resp.headers.get("Retry-After"))
                logger.warning(
                    "Vinted returned HTTP %s on %s (attempt %d/%d) — refreshing session & sleeping %.1fs",
                    resp.status_code,
                    path,
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                self.refresh_session()
                continue

            logger.error("Unexpected Vinted HTTP %s on %s: %s", resp.status_code, path, resp.text[:300])
            resp.raise_for_status()

        raise VintedRateLimitError(
            f"Vinted request to {path} failed after {max_retries} attempts (last HTTP status: {last_status})"
        )

    def fetch_newest_catalog_items(self, page: int = 1) -> list[VintedItem]:
        """Centrally poll the Men's Jeans catalog stream ordered by newest_first."""
        params: dict[str, Any] = {
            "catalog_ids": ",".join(str(cid) for cid in self.config.catalog_ids),
            "order": "newest_first",
            "per_page": self.config.per_page,
            "page": page,
        }
        if self.config.size_ids:
            params["size_ids"] = ",".join(str(sid) for sid in self.config.size_ids)
        payload = self._request_json("/api/v2/catalog/items", params=params)
        raw_items = payload.get("items") or []
        items: list[VintedItem] = []
        for raw in raw_items:
            parsed = self.parse_catalog_item(raw, base_url=self.base_url)
            if parsed is not None:
                items.append(parsed)
        return items

    def enrich_item_details(self, item: VintedItem) -> VintedItem:
        """Fetch full item details (description, all photos, seller metadata) for a pre-filtered item."""
        if not self.config.fetch_item_details:
            return item

        delay = random.uniform(self.config.detail_delay_min_seconds, self.config.detail_delay_max_seconds)
        time.sleep(delay)

        try:
            payload = self._request_json(f"/api/v2/items/{item.item_id}", max_retries=2)
        except Exception as exc:
            logger.warning("Could not enrich item %s details (using catalog data): %s", item.item_id, exc)
            return item

        raw = payload.get("item") if isinstance(payload, dict) else None
        if not isinstance(raw, dict):
            return item

        photos = _extract_photo_urls(raw) or item.photo_urls
        user = raw.get("user") or {}
        description = str(raw.get("description") or item.description or "")
        brand_dto = raw.get("brand_dto") or {}
        brand_id = raw.get("brand_id") or brand_dto.get("id") or item.brand_id
        brand_title = str(raw.get("brand") or brand_dto.get("title") or item.brand_title or "")
        status_id = raw.get("status_id") if raw.get("status_id") is not None else item.status_id
        status_label = str(raw.get("status") or item.status_label or "")
        size_title = str(raw.get("size") or raw.get("size_title") or item.size_title or "")

        return item.model_copy(
            update={
                "description": description,
                "photo_urls": photos,
                "brand_id": int(brand_id) if brand_id is not None else None,
                "brand_title": brand_title,
                "status_id": int(status_id) if status_id is not None else None,
                "status_label": status_label,
                "size_title": size_title,
                "seller_id": user.get("id") or item.seller_id,
                "seller_login": str(user.get("login") or item.seller_login or ""),
                "seller_item_count": user.get("item_count") if user.get("item_count") is not None else item.seller_item_count,
                "seller_country_code": str(
                    user.get("country_iso_code") or user.get("country_code") or item.seller_country_code or ""
                ).upper(),
                "seller_language_hint": str(user.get("locale") or item.seller_language_hint or ""),
            }
        )

    @staticmethod
    def parse_catalog_item(raw: dict[str, Any], base_url: str = "https://www.vinted.de") -> VintedItem | None:
        """Parse a single item dictionary from Vinted's /api/v2/catalog/items response."""
        item_id = raw.get("id")
        if item_id is None:
            return None

        price_eur, currency = _parse_price(raw.get("price"))
        if price_eur is None:
            return None

        raw_url = str(raw.get("url") or raw.get("path") or f"/items/{item_id}")
        url = raw_url if raw_url.startswith("http") else f"{base_url}{raw_url}"

        user = raw.get("user") or {}
        brand_id = raw.get("brand_id")
        if brand_id is None and isinstance(raw.get("brand_dto"), dict):
            brand_id = raw["brand_dto"].get("id")

        brand_title = str(
            raw.get("brand_title")
            or (raw.get("brand_dto") or {}).get("title")
            or raw.get("brand")
            or ""
        )

        status_id = raw.get("status_id")
        status_label = str(raw.get("status") or "")
        photos = _extract_photo_urls(raw)

        return VintedItem(
            item_id=int(item_id),
            title=str(raw.get("title") or "").strip(),
            description=str(raw.get("description") or "").strip(),
            price_eur=price_eur,
            currency=currency,
            brand_id=int(brand_id) if brand_id is not None else None,
            brand_title=brand_title.strip(),
            size_title=str(raw.get("size_title") or raw.get("size") or "").strip(),
            status_id=int(status_id) if status_id is not None else None,
            status_label=status_label.strip(),
            url=url,
            photo_urls=photos,
            seller_id=int(user["id"]) if user.get("id") is not None else None,
            seller_login=str(user.get("login") or ""),
            seller_item_count=int(user["item_count"]) if user.get("item_count") is not None else None,
            seller_country_code=str(user.get("country_iso_code") or user.get("country_code") or "").upper(),
            seller_language_hint=str(user.get("locale") or ""),
            created_at_ts=int(raw["created_at_ts"]) if raw.get("created_at_ts") is not None else None,
        )

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                logger.debug("Ignoring error while closing previous Vinted session")
            self._session = None


def _parse_price(price_field: Any) -> tuple[float | None, str]:
    """Handle both modern Vinted dict prices {'amount': '35.0', 'currency_code': 'EUR'} and scalar values."""
    if isinstance(price_field, dict):
        amount = price_field.get("amount")
        currency = str(price_field.get("currency_code") or "EUR").upper()
        if amount is None:
            return None, currency
        try:
            return float(str(amount).replace(",", ".")), currency
        except ValueError:
            return None, currency
    if price_field is not None:
        try:
            return float(str(price_field).replace(",", ".")), "EUR"
        except ValueError:
            return None, "EUR"
    return None, "EUR"


def _extract_photo_urls(raw: dict[str, Any]) -> list[str]:
    """Extract deduplicated full-size photo URLs from catalog or detail payloads."""
    urls: list[str] = []

    def _add(photo_obj: Any) -> None:
        if not isinstance(photo_obj, dict):
            return
        url = photo_obj.get("full_size_url") or photo_obj.get("url")
        if isinstance(url, str) and url.startswith("http") and url not in urls:
            urls.append(url)

    if isinstance(raw.get("photos"), list):
        for p in raw["photos"]:
            _add(p)
    if isinstance(raw.get("photo"), dict):
        _add(raw["photo"])
    return urls
