"""Main entrypoint and continuous polling loop for the Vinted Snipe Bot."""

from __future__ import annotations

import argparse
import logging
import random
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from vinted_snipe.ai_analyzer import AITransientError, NvidiaVLAnalyzer
from vinted_snipe.config import AppConfig, ScheduleConfig, load_config
from vinted_snipe.local_filter import LocalFilter
from vinted_snipe.models import SnipeAlert
from vinted_snipe.storage import SnipeStorage
from vinted_snipe.tavily_client import TavilyResearcher
from vinted_snipe.telegram_bot import TelegramNotifier
from vinted_snipe.vinted_client import VintedClient, VintedRateLimitError

logger = logging.getLogger("vinted_snipe")


@dataclass
class CycleStats:
    fetched: int = 0
    skipped_seen: int = 0
    rejected_local: int = 0
    rejected_precheck: int = 0
    rejected_final: int = 0
    alerted: int = 0
    deferred: int = 0
    errors: int = 0


class SnipePipeline:
    """Executes the 4-stage funnel for each centrally polled Vinted catalog cycle."""

    def __init__(
        self,
        config: AppConfig,
        vinted: VintedClient,
        storage: SnipeStorage,
        local_filter: LocalFilter,
        analyzer: NvidiaVLAnalyzer | None,
        researcher: TavilyResearcher | None,
        notifier: TelegramNotifier | None,
        dry_run: bool = False,
        seed_only: bool = False,
    ) -> None:
        self.config = config
        self.vinted = vinted
        self.storage = storage
        self.local_filter = local_filter
        self.analyzer = analyzer
        self.researcher = researcher
        self.notifier = notifier
        self.dry_run = dry_run
        self.seed_only = seed_only

    def run_cycle(self) -> CycleStats:
        stats = CycleStats()
        items = self.vinted.fetch_newest_catalog_items(page=1, filter_config=self.config.filters)
        stats.fetched = len(items)
        ai_calls = 0

        for item in items:
            if self.storage.is_seen(item.item_id):
                stats.skipped_seen += 1
                continue

            if self.seed_only:
                self.storage.mark_seen(
                    item.item_id,
                    stage="seed",
                    decision="seeded",
                    title=item.title,
                    brand=item.brand_title,
                    price_eur=item.price_eur,
                )
                continue

            # Stage 1: 0 EUR Local Pre-Filter
            local_res = self.local_filter.evaluate(item)
            if not local_res.passed:
                stats.rejected_local += 1
                self.storage.mark_seen(
                    item.item_id,
                    stage="local_filter",
                    decision=local_res.reason,
                    title=item.title,
                    brand=item.brand_title,
                    price_eur=item.price_eur,
                )
                continue

            # Guard against free-tier API spikes per cycle (leave unseen for next cycle)
            if ai_calls >= self.config.ai.max_ai_calls_per_cycle:
                stats.deferred += 1
                continue

            # Stage 1.5: Enrich full description, all photos & seller metadata
            enriched = self.vinted.enrich_item_details(item)
            enriched_res = self.local_filter.evaluate_enriched(enriched)
            if not enriched_res.passed:
                stats.rejected_local += 1
                self.storage.mark_seen(
                    enriched.item_id,
                    stage="local_filter_enriched",
                    decision=enriched_res.reason,
                    title=enriched.title,
                    brand=enriched.brand_title,
                    price_eur=enriched.price_eur,
                )
                continue

            if self.analyzer is None:
                logger.warning("AI analyzer disabled — skipping item %s", enriched.item_id)
                stats.deferred += 1
                continue

            # Stage 2: NVIDIA 3.5 VL Anti-Reseller + Vibe/Fit Pre-Check
            if ai_calls > 0 and self.config.ai.ai_call_delay_seconds > 0:
                time.sleep(self.config.ai.ai_call_delay_seconds)
            ai_calls += 1
            try:
                precheck = self.analyzer.precheck_item(enriched)
            except AITransientError:
                # Immediately abort remaining AI calls in this cycle so we don't hammer 429/503;
                # leave the item unseen so it will be processed once NVIDIA recovers.
                raise
            except Exception:
                logger.exception("Stage 2 precheck failed for item %s", enriched.item_id)
                stats.errors += 1
                continue

            if (
                not precheck.is_private_seller
                or precheck.disqualified_criteria
                or precheck.vibe_score < self.config.ai.min_vibe_score_for_research
            ):
                stats.rejected_precheck += 1
                reason = (
                    f"reseller:{precheck.private_seller_reason}"
                    if not precheck.is_private_seller
                    else f"vibe={precheck.vibe_score},disq={precheck.disqualified_criteria}"
                )
                logger.info(
                    "Rejected Stage 2 [%s] %s (%s EUR): %s",
                    enriched.item_id,
                    enriched.brand_title,
                    enriched.price_eur,
                    reason,
                )
                self.storage.mark_seen(
                    enriched.item_id,
                    stage="vision_precheck",
                    decision=reason[:250],
                    score=precheck.vibe_score,
                    title=enriched.title,
                    brand=enriched.brand_title,
                    price_eur=enriched.price_eur,
                )
                continue

            # Stage 3a: Tavily Web Research (brand fake markers cached + market price)
            research = (
                self.researcher.research_item(enriched, model_guess=precheck.detected_model_guess)
                if self.researcher is not None
                else None
            )

            # Stage 3b: Final NVIDIA 3.5 VL Evaluation (Fake-Check, Fit, Price, Message)
            try:
                from vinted_snipe.models import TavilyResearchResult

                evaluation = self.analyzer.final_evaluate_item(
                    enriched,
                    precheck,
                    research if research is not None else TavilyResearchResult(),
                )
            except AITransientError:
                raise
            except Exception:
                logger.exception("Stage 3b final evaluation failed for item %s", enriched.item_id)
                stats.errors += 1
                continue

            is_top_hit = (
                evaluation.is_private_seller
                and evaluation.fake_risk != "high"
                and evaluation.fit_compatible
                and evaluation.overall_score >= self.config.ai.min_alert_score
            )

            if not is_top_hit:
                stats.rejected_final += 1
                reason = (
                    f"score={evaluation.overall_score},private={evaluation.is_private_seller},"
                    f"fake={evaluation.fake_risk},fit={evaluation.fit_compatible}"
                )
                logger.info(
                    "Rejected Stage 3 [%s] %s (%s EUR): %s",
                    enriched.item_id,
                    enriched.brand_title,
                    enriched.price_eur,
                    reason,
                )
                self.storage.mark_seen(
                    enriched.item_id,
                    stage="final_evaluation",
                    decision=reason,
                    score=evaluation.overall_score,
                    title=enriched.title,
                    brand=enriched.brand_title,
                    price_eur=enriched.price_eur,
                )
                continue

            # Stage 4: Telegram Alert
            alert = SnipeAlert(item=enriched, evaluation=evaluation)
            if self.dry_run:
                logger.info(
                    "[DRY-RUN] Would send Telegram alert for item %s (score %d/10):\n%s",
                    enriched.item_id,
                    evaluation.overall_score,
                    self.notifier.format_caption(alert) if self.notifier else evaluation.model_dump_json(),
                )
                sent = True
            elif self.notifier is not None:
                sent = self.notifier.send_alert(alert)
            else:
                sent = False

            if sent:
                stats.alerted += 1
                self.storage.mark_seen(
                    enriched.item_id,
                    stage="alerted",
                    decision="sent_dry_run" if self.dry_run else "sent",
                    score=evaluation.overall_score,
                    title=enriched.title,
                    brand=enriched.brand_title,
                    price_eur=enriched.price_eur,
                )
            else:
                stats.errors += 1

        return stats


def is_within_active_window(schedule: ScheduleConfig, now: datetime | None = None) -> bool:
    """Return True if current local time is inside [active_start_hour, active_end_hour)."""
    if schedule.active_start_hour is None or schedule.active_end_hour is None:
        return True
    tz = ZoneInfo(schedule.timezone)
    current = now.astimezone(tz) if now is not None else datetime.now(tz)
    start = schedule.active_start_hour % 24
    end = schedule.active_end_hour % 24
    if start == end:
        return True
    if start < end:
        return start <= current.hour < end
    return current.hour >= start or current.hour < end


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vinted Snipe Bot")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")
    parser.add_argument("--dry-run", action="store_true", help="Run full analysis without sending Telegram alerts")
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Mark current catalog items as seen without running AI/alerts (useful on first run)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    _configure_logging(config.secrets.log_level)

    storage = SnipeStorage(config.storage.sqlite_path)
    vinted = VintedClient(config.vinted, proxy_url=config.secrets.vinted_proxy_url)
    local_filter = LocalFilter(config.filters)

    analyzer = None if args.seed_only else NvidiaVLAnalyzer(config)
    researcher = (
        None
        if args.seed_only
        else TavilyResearcher(
            api_key=config.secrets.tavily_api_key,
            storage=storage,
            brand_cache_days=config.ai.brand_fake_cache_days,
            item_keyword=config.bot.tavily_item_keyword,
            legit_check_suffix=config.bot.tavily_legit_check_suffix,
        )
    )
    notifier = (
        None
        if args.seed_only
        else TelegramNotifier(
            bot_token=config.secrets.telegram_bot_token,
            chat_id=config.secrets.telegram_chat_id,
            fallback_label=config.bot.telegram_fallback_label,
        )
    )

    pipeline = SnipePipeline(
        config=config,
        vinted=vinted,
        storage=storage,
        local_filter=local_filter,
        analyzer=analyzer,
        researcher=researcher,
        notifier=notifier,
        dry_run=args.dry_run,
        seed_only=args.seed_only,
    )

    stop_requested = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        logger.info("Received signal %s — shutting down gracefully...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info(
        "Starting %s (domain=.%s, catalog_ids=%s, brands=%d, max_price=%.0f EUR, seen=%d, window=%s-%s %s)",
        config.bot.name,
        config.vinted.domain,
        config.vinted.catalog_ids,
        len(config.filters.brand_ids),
        config.filters.max_price_eur,
        storage.count_seen(),
        config.schedule.active_start_hour,
        config.schedule.active_end_hour,
        config.schedule.timezone,
    )

    was_paused = False
    consecutive_ai_transient_errors = 0
    try:
        while not stop_requested:
            if not args.once and not args.seed_only and not is_within_active_window(config.schedule):
                if not was_paused:
                    logger.info(
                        "Outside active window (%02d:00-%02d:00 %s) — pausing until next active window.",
                        config.schedule.active_start_hour,
                        config.schedule.active_end_hour,
                        config.schedule.timezone,
                    )
                    was_paused = True
                for _ in range(30):
                    if stop_requested:
                        break
                    time.sleep(1.0)
                continue

            if was_paused:
                logger.info("Entered active window — resuming polling.")
                was_paused = False

            try:
                stats = pipeline.run_cycle()
                consecutive_ai_transient_errors = 0
                logger.info(
                    "Cycle complete | fetched=%d seen=%d local_rej=%d pre_rej=%d final_rej=%d alerted=%d deferred=%d errors=%d",
                    stats.fetched,
                    stats.skipped_seen,
                    stats.rejected_local,
                    stats.rejected_precheck,
                    stats.rejected_final,
                    stats.alerted,
                    stats.deferred,
                    stats.errors,
                )
            except AITransientError as exc:
                consecutive_ai_transient_errors += 1
                base_cd = max(30, config.ai.ai_rate_limit_cooldown_seconds)
                cooldown = min(base_cd * (2 ** (consecutive_ai_transient_errors - 1)), 600)
                logger.warning(
                    "NVIDIA NIM rate-limited/unavailable (%s) — cooling down %ds (streak=%d)",
                    exc,
                    cooldown,
                    consecutive_ai_transient_errors,
                )
                if args.once:
                    return 1
                slept = 0.0
                while slept < cooldown and not stop_requested:
                    time.sleep(1.0)
                    slept += 1.0
                continue
            except VintedRateLimitError as exc:
                cooldown = min(config.vinted.max_backoff_seconds, 180)
                logger.warning("Vinted rate-limited/blocked: %s — cooling down %ds", exc, cooldown)
                if args.once:
                    return 1
                time.sleep(cooldown)
            except Exception:
                logger.exception("Unhandled error in polling cycle")
                if args.once:
                    return 1

            if args.once or args.seed_only:
                break

            sleep_s = config.vinted.poll_interval_seconds + random.uniform(
                0.0, float(config.vinted.poll_jitter_seconds)
            )
            logger.debug("Sleeping %.1fs until next poll...", sleep_s)
            slept = 0.0
            while slept < sleep_s and not stop_requested:
                chunk = min(1.0, sleep_s - slept)
                time.sleep(chunk)
                slept += chunk
    finally:
        vinted.close()
        storage.close()
        logger.info("Vinted Snipe Bot stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(cli())
