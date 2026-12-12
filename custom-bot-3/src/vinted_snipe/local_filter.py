"""Stage 1 (0 EUR) local pre-filter for Vinted catalog items."""

from __future__ import annotations

import re

from vinted_snipe.config import FilterConfig
from vinted_snipe.models import LocalFilterResult, VintedItem


class LocalFilter:
    """Fast, zero-cost local filter executed on centrally polled catalog items."""

    def __init__(self, config: FilterConfig) -> None:
        self.config = config
        self._brand_id_set = set(config.brand_ids)
        self._brand_name_set = {b.strip().lower() for b in config.brand_names if b.strip()}
        self._allowed_status_ids = set(config.allowed_status_ids)
        self._allowed_status_labels = {s.strip().lower() for s in config.allowed_status_labels if s.strip()}
        self._blacklist_patterns: list[tuple[str, re.Pattern[str]]] = [
            (kw, re.compile(rf"(?<!\w){re.escape(kw.strip().lower())}(?!\w)", re.IGNORECASE))
            for kw in config.blacklist_keywords
            if kw.strip()
        ]

    def evaluate(self, item: VintedItem) -> LocalFilterResult:
        """Run all local Stage 1 checks on a Vinted item."""
        if not item.photo_urls:
            return LocalFilterResult(passed=False, reason="no_photos")

        if item.currency and item.currency.upper() != "EUR":
            return LocalFilterResult(passed=False, reason=f"unsupported_currency:{item.currency}")

        if item.price_eur > self.config.max_price_eur:
            return LocalFilterResult(
                passed=False,
                reason=f"price_too_high:{item.price_eur:.2f}>{self.config.max_price_eur:.2f}",
            )

        if item.price_eur < self.config.min_price_eur:
            return LocalFilterResult(
                passed=False,
                reason=f"price_too_low:{item.price_eur:.2f}<{self.config.min_price_eur:.2f}",
            )

        if not self._matches_brand(item):
            return LocalFilterResult(
                passed=False,
                reason=f"brand_not_whitelisted:id={item.brand_id},title={item.brand_title}",
            )

        if not self._matches_condition(item):
            return LocalFilterResult(
                passed=False,
                reason=f"condition_rejected:id={item.status_id},label={item.status_label}",
            )

        if item.seller_is_business:
            return LocalFilterResult(passed=False, reason="seller_is_business")

        if (
            self.config.max_seller_item_count > 0
            and item.seller_item_count is not None
            and item.seller_item_count > self.config.max_seller_item_count
        ):
            return LocalFilterResult(
                passed=False,
                reason=f"seller_item_count_reseller:{item.seller_item_count}",
            )

        matched_kw = self.find_blacklisted_keyword(f"{item.title}\n{item.description}")
        if matched_kw:
            return LocalFilterResult(passed=False, reason=f"blacklist_keyword:{matched_kw}")

        return LocalFilterResult(passed=True, reason="ok")

    def evaluate_enriched(self, item: VintedItem) -> LocalFilterResult:
        """Re-check description blacklist, condition, and seller volume after fetching full item details."""
        if item.seller_is_business:
            return LocalFilterResult(passed=False, reason="seller_is_business")

        if (
            self.config.max_seller_item_count > 0
            and item.seller_item_count is not None
            and item.seller_item_count > self.config.max_seller_item_count
        ):
            return LocalFilterResult(
                passed=False,
                reason=f"seller_item_count_reseller:{item.seller_item_count}",
            )

        if not self._matches_condition(item):
            return LocalFilterResult(
                passed=False,
                reason=f"condition_rejected:id={item.status_id},label={item.status_label}",
            )

        matched_kw = self.find_blacklisted_keyword(f"{item.title}\n{item.description}")
        if matched_kw:
            return LocalFilterResult(passed=False, reason=f"blacklist_keyword:{matched_kw}")

        return LocalFilterResult(passed=True, reason="ok")

    def _matches_brand(self, item: VintedItem) -> bool:
        if not self._brand_id_set and not self._brand_name_set:
            return True
        if item.brand_id is not None:
            return item.brand_id in self._brand_id_set or (
                bool(item.brand_title) and item.brand_title.strip().lower() in self._brand_name_set
            )
        if self._brand_name_set and item.brand_title:
            return item.brand_title.strip().lower() in self._brand_name_set
        # When Vinted's SSR catalog card omits numeric brand_id (already server-filtered by brand_ids[]),
        # allow it through and verify exact brand_id after item detail enrichment.
        return True

    def _matches_condition(self, item: VintedItem) -> bool:
        if not self._allowed_status_ids and not self._allowed_status_labels:
            return True
        if item.status_id is not None:
            return item.status_id in self._allowed_status_ids
        if item.status_label:
            return item.status_label.strip().lower() in self._allowed_status_labels
        # If Vinted omitted both fields in the catalog list response, defer to enriched check.
        return True

    def find_blacklisted_keyword(self, text: str) -> str | None:
        if not text:
            return None
        for kw, pattern in self._blacklist_patterns:
            if pattern.search(text):
                return kw
        return None
