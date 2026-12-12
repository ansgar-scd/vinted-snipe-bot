"""Stage 4: Telegram notification sender for top-scoring Vinted snipes."""

from __future__ import annotations

import html
import logging

import httpx

from vinted_snipe.models import SnipeAlert

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Sends rich HTML photo alerts with direct copyable negotiation messages via Telegram Bot API."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        fallback_label: str = "Beanie",
        timeout: float = 15.0,
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.fallback_label = fallback_label
        self.timeout = timeout
        self._api_base = f"https://api.telegram.org/bot{bot_token}"

    def format_caption(self, alert: SnipeAlert) -> str:
        """Build a concise HTML message (<= 1024 chars for Telegram photo captions)."""
        item = alert.item
        ev = alert.evaluation
        e = html.escape

        market_str = (
            f"~{ev.estimated_market_value_eur:.0f} €"
            if ev.estimated_market_value_eur is not None
            else "k. A."
        )
        fake_badge = {"low": "OK", "medium": "Prüfen", "high": "RISIKO"}.get(ev.fake_risk, ev.fake_risk)

        lines = [
            f"<b>SNIPE {ev.overall_score}/10</b> | <b>{e(item.brand_title or self.fallback_label)}</b> ({e(item.size_title or 'One Size')})",
            f"<b>{item.price_eur:.0f} €</b> (Markt: {market_str}) | Lowball: <b>{ev.suggested_lowball_eur:.0f} €</b>",
            f'<a href="{e(item.url)}">Zum Vinted-Inserat</a>',
            "",
            f"<b>Vibe ({ev.vibe_score}/10):</b> {e(_truncate(ev.vibe_summary, 140))}",
            f"<b>Privat:</b> {e(_truncate(ev.private_seller_summary, 100))}",
            f"<b>Fake ({fake_badge}):</b> {e(_truncate(ev.fake_check_summary, 120))}",
            f"<b>Fit:</b> {e(_truncate(ev.fit_summary, 130))}",
            f"<b>Preis:</b> {e(_truncate(ev.price_summary, 110))}",
            "",
            f"<b>Nachricht ({e(ev.seller_language)}) — antippen zum Kopieren:</b>",
            f"<pre>{e(_truncate(ev.negotiation_message, 260))}</pre>",
        ]
        caption = "\n".join(lines)
        if len(caption) > 1020:
            caption = caption[:1014] + "</pre>"
        return caption

    def send_alert(self, alert: SnipeAlert) -> bool:
        """Send a photo alert to Telegram, falling back to sendMessage if photo upload fails."""
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram credentials missing — skipping send for item %s.", alert.item.item_id)
            return False

        caption = self.format_caption(alert)
        photo_url = alert.item.primary_photo_url

        with httpx.Client(timeout=self.timeout) as client:
            if photo_url:
                resp = client.post(
                    f"{self._api_base}/sendPhoto",
                    json={
                        "chat_id": self.chat_id,
                        "photo": photo_url,
                        "caption": caption,
                        "parse_mode": "HTML",
                    },
                )
                if resp.is_success:
                    return True
                logger.warning(
                    "Telegram sendPhoto failed (HTTP %s: %s) — falling back to sendMessage.",
                    resp.status_code,
                    resp.text[:200],
                )

            fallback_resp = client.post(
                f"{self._api_base}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": caption,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": False,
                },
            )
            if not fallback_resp.is_success:
                logger.error(
                    "Telegram sendMessage failed (HTTP %s): %s",
                    fallback_resp.status_code,
                    fallback_resp.text[:200],
                )
                return False
            return True


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"
