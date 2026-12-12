"""Stage 3a: Tavily web search for brand-specific fake markers and realistic market prices."""

from __future__ import annotations

import logging
from typing import Any

from tavily import TavilyClient

from vinted_snipe.models import TavilyResearchResult, VintedItem
from vinted_snipe.storage import SnipeStorage

logger = logging.getLogger(__name__)


class TavilyResearcher:
    """Queries Tavily for brand legit-check indicators (cached) and item model market pricing."""

    def __init__(
        self,
        api_key: str,
        storage: SnipeStorage,
        brand_cache_days: int = 30,
        item_keyword: str = "beanie",
        legit_check_suffix: str = "legit check how to spot fake tags embroidery knit",
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.storage = storage
        self.brand_cache_days = brand_cache_days
        self.item_keyword = item_keyword.strip() or "item"
        self.legit_check_suffix = legit_check_suffix.strip() or "legit check how to spot fake tags"
        self._client = client if client is not None else (TavilyClient(api_key=api_key) if api_key else None)

    def research_item(self, item: VintedItem, model_guess: str = "") -> TavilyResearchResult:
        """Fetch brand fake-check guides (cached) and model market value via Tavily."""
        if self._client is None:
            logger.warning("TAVILY_API_KEY not configured — skipping Tavily web research.")
            return TavilyResearchResult()

        sources: list[str] = []
        brand = item.brand_title.strip()
        fake_markers = self._get_or_fetch_brand_fake_markers(brand, sources)
        price_summary = self._fetch_market_price_summary(brand, item.title, model_guess, sources)

        return TavilyResearchResult(
            brand_fake_markers=fake_markers,
            market_price_summary=price_summary,
            sources=sources[:6],
        )

    def _get_or_fetch_brand_fake_markers(self, brand: str, sources: list[str]) -> str:
        if not brand:
            return ""

        cached = self.storage.get_brand_fake_markers(brand, max_age_days=self.brand_cache_days)
        if cached:
            logger.debug("Using cached Tavily fake markers for brand '%s'", brand)
            return cached

        query = f"{brand} {self.item_keyword} {self.legit_check_suffix}"
        try:
            res = self._client.search(
                query=query,
                search_depth="basic",
                max_results=3,
                include_answer=True,
            )
            summary = _format_tavily_response(res, sources)
            if summary:
                self.storage.set_brand_fake_markers(brand, summary)
            return summary
        except Exception as exc:
            logger.warning("Tavily fake-check search failed for '%s': %s", brand, exc)
            return ""

    def _fetch_market_price_summary(
        self,
        brand: str,
        title: str,
        model_guess: str,
        sources: list[str],
    ) -> str:
        descriptor = model_guess.strip() or title.strip()
        query = f"{brand} {descriptor} {self.item_keyword} retail price secondhand resale value EUR"
        try:
            res = self._client.search(
                query=query,
                search_depth="basic",
                max_results=4,
                include_answer=True,
            )
            return _format_tavily_response(res, sources)
        except Exception as exc:
            logger.warning("Tavily price search failed for '%s': %s", query, exc)
            return ""


def _format_tavily_response(response: dict[str, Any], sources: list[str]) -> str:
    parts: list[str] = []
    answer = response.get("answer")
    if isinstance(answer, str) and answer.strip():
        parts.append(f"Summary: {answer.strip()}")

    for result in response.get("results") or []:
        if not isinstance(result, dict):
            continue
        url = result.get("url")
        if isinstance(url, str) and url and url not in sources:
            sources.append(url)
        title = str(result.get("title") or "").strip()
        content = str(result.get("content") or "").strip()
        if content:
            snippet = content[:350]
            parts.append(f"- {title}: {snippet}")

    return "\n".join(parts)[:1800]
