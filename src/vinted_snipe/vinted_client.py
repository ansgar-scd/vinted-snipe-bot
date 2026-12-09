"""Lightweight, browser-free Vinted client using curl_cffi TLS fingerprinting & Next.js SSR JSON."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any

from curl_cffi import requests as cffi_requests

from vinted_snipe.config import FilterConfig, VintedConfig
from vinted_snipe.models import VintedItem

logger = logging.getLogger(__name__)

_NEXT_F_RE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)</script>', re.DOTALL)


class VintedRateLimitError(RuntimeError):
    """Raised when Vinted returns 429 or repeated 401/403 blocks."""


class VintedClient:
    """Direct HTTP client for Vinted's central catalog stream & item detail pages.

    Uses curl_cffi browser TLS impersonation, cookie/session recycling,
    and clean exponential backoff on 401/403/429 responses (zero headless browser overhead).
    """

    def __init__(self, config: VintedConfig, proxy_url: str | None = None) -> None:
        self.config = config
        self.base_url = f"https://www.vinted.{config.domain}"
        self.proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
        self._session: cffi_requests.Session | None = None
        self._session_created_at: float = 0.0
        self._consecutive_errors: int = 0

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

        logger.info(
            "Initializing fresh Vinted session (%s, impersonate=%s)",
            self.base_url,
            self.config.impersonate,
        )
        session = cffi_requests.Session(impersonate=self.config.impersonate)
        if self.proxies:
            session.proxies = self.proxies

        resp = session.get(f"{self.base_url}/", timeout=20)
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

    def _request_text(
        self,
        url: str,
        params: list[tuple[str, str]] | dict[str, Any] | None = None,
        max_retries: int = 3,
    ) -> str:
        last_status: int | None = None

        for attempt in range(1, max_retries + 1):
            session = self._ensure_session()
            try:
                resp = session.get(url, params=params, timeout=25)
            except Exception as exc:
                self._consecutive_errors += 1
                backoff = self.compute_backoff_seconds()
                logger.warning(
                    "Vinted network error on %s (attempt %d/%d): %s — backing off %.1fs",
                    url,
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
                return resp.text

            if resp.status_code in (401, 403, 429):
                self._consecutive_errors += 1
                backoff = self.compute_backoff_seconds(resp.headers.get("Retry-After"))
                logger.warning(
                    "Vinted returned HTTP %s on %s (attempt %d/%d) — refreshing session & sleeping %.1fs",
                    resp.status_code,
                    url,
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                self.refresh_session()
                continue

            logger.error("Unexpected Vinted HTTP %s on %s: %s", resp.status_code, url, resp.text[:300])
            resp.raise_for_status()

        raise VintedRateLimitError(
            f"Vinted request to {url} failed after {max_retries} attempts (last HTTP status: {last_status})"
        )

    def build_catalog_params(
        self,
        page: int = 1,
        filter_config: FilterConfig | None = None,
    ) -> list[tuple[str, str]]:
        """Build query params for a single central /catalog poll."""
        params: list[tuple[str, str]] = [("order", "newest_first")]
        if page > 1:
            params.append(("page", str(page)))
        for cid in self.config.catalog_ids:
            params.append(("catalog[]", str(cid)))
        for sid in self.config.size_ids:
            params.append(("size_ids[]", str(sid)))
        if filter_config is not None:
            for bid in filter_config.brand_ids:
                params.append(("brand_ids[]", str(bid)))
            for status_id in filter_config.allowed_status_ids:
                params.append(("status_ids[]", str(status_id)))
            if filter_config.max_price_eur > 0:
                params.append(("price_to", str(int(filter_config.max_price_eur))))
            if filter_config.min_price_eur > 0:
                params.append(("price_from", str(int(filter_config.min_price_eur))))
        return params

    def fetch_newest_catalog_items(
        self,
        page: int = 1,
        filter_config: FilterConfig | None = None,
    ) -> list[VintedItem]:
        """Centrally poll the Men's Jeans catalog stream ordered by newest_first."""
        params = self.build_catalog_params(page=page, filter_config=filter_config)
        html_text = self._request_text(f"{self.base_url}/catalog", params=params)
        raw_items = extract_ssr_catalog_items(html_text)
        items: list[VintedItem] = []
        for raw in raw_items:
            parsed = self.parse_catalog_item(raw, base_url=self.base_url)
            if parsed is not None:
                items.append(parsed)
        return items

    def enrich_item_details(self, item: VintedItem) -> VintedItem:
        """Fetch full item details (description, all photos, exact brand_id) via item SSR page."""
        if not self.config.fetch_item_details:
            return item

        delay = random.uniform(self.config.detail_delay_min_seconds, self.config.detail_delay_max_seconds)
        time.sleep(delay)

        try:
            html_text = self._request_text(item.url, max_retries=2)
        except Exception as exc:
            logger.warning("Could not enrich item %s details (using catalog data): %s", item.item_id, exc)
            return item

        details = extract_ssr_item_details(html_text)
        if not details:
            return item

        updates: dict[str, Any] = {}
        if details.get("description"):
            updates["description"] = details["description"]
        if details.get("photo_urls"):
            updates["photo_urls"] = details["photo_urls"]
        if details.get("brand_id") is not None:
            updates["brand_id"] = details["brand_id"]

        return item.model_copy(update=updates) if updates else item

    @staticmethod
    def parse_catalog_item(raw: dict[str, Any], base_url: str = "https://www.vinted.de") -> VintedItem | None:
        """Parse a single item from either Vinted's 2026 SSR productItem schema or legacy API v2."""
        # Modern 2026 SSR wrapper: {"id": ..., "productItem": {...}}
        pi = raw.get("productItem") if isinstance(raw.get("productItem"), dict) else raw

        item_id = pi.get("id") or raw.get("id")
        if item_id is None:
            return None

        price_eur, currency = _parse_price(pi.get("price"))
        if price_eur is None:
            return None

        raw_url = str(pi.get("url") or pi.get("path") or f"/items/{item_id}")
        url = raw_url if raw_url.startswith("http") else f"{base_url}{raw_url}"

        user = pi.get("user") if isinstance(pi.get("user"), dict) else {}
        item_box = pi.get("itemBox") if isinstance(pi.get("itemBox"), dict) else {}

        brand_id = pi.get("brand_id")
        if brand_id is None and isinstance(pi.get("brand_dto"), dict):
            brand_id = pi["brand_dto"].get("id")

        brand_title = str(
            pi.get("brand_title")
            or (pi.get("brand_dto") or {}).get("title")
            or pi.get("brand")
            or item_box.get("firstLine")
            or ""
        ).strip()

        size_title = str(pi.get("size_title") or pi.get("size") or "").strip()
        status_label = str(pi.get("status") or "").strip()

        # SSR itemBox.secondLine looks like "W33 · Very good" or "L · Sehr gut"
        second_line = str(item_box.get("secondLine") or "")
        if second_line and ("·" in second_line):
            parts = [p.strip() for p in second_line.split("·", 1)]
            if not size_title and parts[0]:
                size_title = parts[0]
            if not status_label and len(parts) > 1 and parts[1]:
                status_label = parts[1]

        status_id = pi.get("status_id")
        photos = _extract_photo_urls(pi)

        return VintedItem(
            item_id=int(item_id),
            title=str(pi.get("title") or "").strip(),
            description=str(pi.get("description") or "").strip(),
            price_eur=price_eur,
            currency=currency,
            brand_id=int(brand_id) if brand_id is not None else None,
            brand_title=brand_title,
            size_title=size_title,
            status_id=int(status_id) if status_id is not None else None,
            status_label=status_label,
            url=url,
            photo_urls=photos,
            seller_id=int(user["id"]) if user.get("id") is not None else None,
            seller_login=str(user.get("login") or ""),
            seller_is_business=bool(user.get("isBusiness") or user.get("business") or False),
            seller_item_count=int(user["item_count"]) if user.get("item_count") is not None else None,
            seller_country_code=str(user.get("country_iso_code") or user.get("country_code") or "").upper(),
            seller_language_hint=str(user.get("locale") or ""),
            created_at_ts=int(pi["created_at_ts"]) if pi.get("created_at_ts") is not None else None,
        )

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                logger.debug("Ignoring error while closing previous Vinted session")
            self._session = None


def _decode_next_f_stream(html_text: str) -> str:
    """Decode Next.js App Router self.__next_f.push([1, "..."]) chunks into a single string."""
    parts: list[str] = []
    for chunk in _NEXT_F_RE.findall(html_text):
        try:
            parts.append(json.loads(f'"{chunk}"'))
        except Exception:
            logger.debug("Skipping malformed Next.js SSR chunk")
            continue
    return "".join(parts)


def extract_ssr_catalog_items(html_text: str) -> list[dict[str, Any]]:
    """Extract the embedded items array from Vinted's /catalog Next.js SSR response."""
    stream = _decode_next_f_stream(html_text)
    if not stream:
        return []
    idx = stream.find('"items":[{')
    if idx == -1:
        return []
    arr_start = stream.find("[", idx)
    try:
        items, _ = json.JSONDecoder().raw_decode(stream, arr_start)
        return items if isinstance(items, list) else []
    except Exception as exc:
        logger.warning("Failed to decode SSR catalog items array: %s", exc)
        return []


def extract_ssr_item_details(html_text: str) -> dict[str, Any]:
    """Extract full description, all photo URLs, and numeric brand_id from an item's SSR page."""
    stream = _decode_next_f_stream(html_text)
    if not stream:
        return {}

    decoder = json.JSONDecoder()
    result: dict[str, Any] = {}

    desc_pos = stream.find('"description":"')
    if desc_pos != -1:
        try:
            desc_val, _ = decoder.raw_decode(stream, desc_pos + len('"description":'))
            if isinstance(desc_val, str):
                result["description"] = desc_val.strip()
        except Exception:
            logger.debug("Failed to decode SSR item description")

    brand_match = re.search(r'"brand_id"\s*:\s*"?(\d+)"?', stream)
    if brand_match:
        result["brand_id"] = int(brand_match.group(1))

    photos_pos = stream.find('"photos":[{')
    if photos_pos != -1:
        arr_start = stream.find("[", photos_pos)
        try:
            photos_arr, _ = decoder.raw_decode(stream, arr_start)
            if isinstance(photos_arr, list):
                urls = _extract_photo_urls({"photos": photos_arr})
                if urls:
                    result["photo_urls"] = urls
        except Exception:
            logger.debug("Failed to decode SSR item photos")

    return result


def _parse_price(price_field: Any) -> tuple[float | None, str]:
    """Handle dict prices ({amount, currencyCode/currency_code}) and scalar values."""
    if isinstance(price_field, dict):
        amount = price_field.get("amount")
        currency = str(price_field.get("currencyCode") or price_field.get("currency_code") or "EUR").upper()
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
    if not urls and isinstance(raw.get("thumbnailUrl"), str) and raw["thumbnailUrl"].startswith("http"):
        urls.append(raw["thumbnailUrl"])
    return urls
