"""Stage 2 & 3b: NVIDIA 3.5 VL vision & structured evaluation for Vinted items (Beanies / configurable)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import APITimeoutError, InternalServerError, NotFoundError, OpenAI, RateLimitError

from vinted_snipe.config import AppConfig
from vinted_snipe.models import (
    FinalEvaluationResult,
    TavilyResearchResult,
    VintedItem,
    VisionPreCheckResult,
)

logger = logging.getLogger(__name__)


class AITransientError(RuntimeError):
    """Raised when NVIDIA NIM returns 429 RateLimitError or transient 5xx/timeout errors."""


VIBE_AND_FIT_CRITERIA = (
    "Die gesuchte Strickmütze entspricht der zeitgenössischen jugendlichen Straßenmode (Jahr 2026) "
    "mit Rückgriff auf die urbane Jugend-, Musik- und Rollbrett-Kultur der späten 1990er und frühen "
    "2000er Jahre und erzeugt eine schmale, geschlossene sowie bündige Schädelform ohne seitlichen "
    "Stoffüberstand und ohne voluminösen Randwulst. Geometrisch erfüllt sie die Vorgaben bei einer "
    "eng kopfanliegenden Grundform mit einem Höhe-zu-Breite-Verhältnis von etwa 1:1 bis 1,2:1, wobei "
    "die Krone direkt am Schädel anliegt oder maximal leicht gestaucht nach oben absteht, ohne nach "
    "hinten abzukippen. Die Bauweise ist zwingend umschlaglos mit einem flachen, einfachen Strick- "
    "oder Saumabschluss ohne umgeklappte Stofflage. Die Mütze sitzt tief auf dem Kopf, sodass die "
    "Unterkante direkt über oder auf den Augenbrauen und deutlich unterhalb der Stirn-Haar-Linie "
    "endet und die Ohren mindestens zur Hälfte bis vollständig bedeckt. Das Material besteht aus "
    "gleichmäßigem Feinstrick (glatt rechts), feinem bis mittlerem Rippstrick oder einem feinen "
    "Waffelmuster mit flacher, formstabiler Oberfläche ohne voluminöse Erhebungen. Farblich weist "
    "sie eine kontrastreiche zweifarbige Gestaltung, vollflächige Musterungen wie Tarnmuster, "
    "Streifen oder grafische Flächen oder eine einfarbige Basis in Weiß, Schwarz, Grau oder "
    "Erdtönen auf. Zulässige Veredelungen sind ausschließlich großflächige, direkt in den Strick "
    "eingearbeitete Grafiken (Einstrickmuster), vollflächige Textilaufdrucke (teilweise mit "
    "verwaschener Optik) oder markante, direkt auf den Stoff aufgebrachte Schriftzug-Stickereien im "
    "unteren Rand- oder Seitenbereich. Sofort als nicht erfüllt aussortiert wird jede Strickmütze, "
    "die mindestens eines der folgenden Ausschlusskriterien aufweist: einen umgeklappten unteren "
    "Stoffrand beliebiger Breite, Anbauteile wie Bommel, Quasten, Schirme, Ohrenklappen, Kordeln "
    "oder angenähte Tierohren, eine stark verlängerte und schlaff nach hinten oder zur Seite "
    "abfallende Krone, einen hohen Sitz deutlich oberhalb der Ohren oder weit hinter der "
    "Stirn-Haar-Linie, Grobstrick mit sehr dicken Maschen, Zopfmuster, Noppenmuster oder stark "
    "flauschige und langhaarige Oberflächen sowie aufgenähte Fremd-Applikationen wie quadratische "
    "oder rechteckige Webetiketten, Kunstleder-Aufnäher, Metallplaketten oder Strassbesatz."
)

AUTHENTICITY_CRITERIA = (
    "Die visuelle Echtheitsprüfung einer Marken-Beanie bzw. Strickmütze basiert auf vier objektiv "
    "prüfbaren Kriterien: Strickqualität und Maschenbild, Veredelung (Einstrickmuster/Jacquard, "
    "Stickerei oder Druck), Typografie & Logos sowie Pflege- und Markenetiketten im Inneren. "
    "Originale zeigen gleichmäßige Maschendichte ohne schiefe oder verzogene Kronennähte, "
    "saubere Abnäher am Scheitel, dichte und präzise konturierte Stickereien ohne lose "
    "Verbindungsfäden oder unsaubere Buchstabenabstände sowie gestochen scharf gedruckte bzw. "
    "sauber gewebte Innenetiketten mit fehlerfreier Rechtschreibung, korrektem Markenlogo und "
    "plausiblen Material- und Herkunftsangaben. Billige Fälschungen fallen durch verzerrte Logos, "
    "dünnen labberigen Strick, unsaubere Schriftzüge, Rechtschreibfehler auf Waschzetteln oder "
    "generische No-Name-Etiketten auf."
)

PRIVATE_SELLER_CRITERIA = (
    "Nur echte Privatverkäufer durchlassen: Typische, unperfekte Alltags-/Handyfotos "
    "(z. B. auf Bett, Teppich, Holzboden, Tisch, leicht ungleichmäßiges Tageslicht), "
    "offensichtlich privater Verkauf (z. B. Fehlkauf, Schrankleiche oder aus eigenem Besitz). "
    "Reseller STRIKT aussortieren: Professionelle Flatlays (z. B. auf Beton-/Steinboden, "
    "Studiobeleuchtung, perfekt symmetrisch drapiert/bearbeitet, entfernter Hintergrund, "
    "Wasserzeichen, professionelle Vintage-Shop-Ästhetik) oder offensichtliche gewerbliche "
    "Reseller-Accounts/Texte ('Vintage Archive', 'Curated', 'Y2K Grunge Opium Archive' Spam-Tags)."
)

DEFAULT_SYSTEM_ROLE = (
    "Du bist ein extrem strenger, analytischer Streetwear- & Vintage-Beanie-Scout. "
    "Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt ohne Markdown-Text drumherum."
)


class NvidiaVLAnalyzer:
    """Calls NVIDIA NIM & optional Groq Vision endpoints (OpenAI-compatible) with automatic fallback."""

    def __init__(self, config: AppConfig, client: Any | None = None, groq_client: Any | None = None) -> None:
        self.config = config
        self.model = config.secrets.nvidia_model
        self._backends: list[tuple[str, Any, str, int]] = []

        nvidia_client = client
        if nvidia_client is None and config.secrets.nvidia_api_key:
            nvidia_client = OpenAI(
                base_url=config.secrets.nvidia_base_url,
                api_key=config.secrets.nvidia_api_key,
            )

        g_client = groq_client
        if g_client is None and config.secrets.groq_api_key:
            g_client = OpenAI(
                base_url=config.secrets.groq_base_url,
                api_key=config.secrets.groq_api_key,
            )

        nvidia_entries: list[tuple[str, Any, str, int]] = []
        if nvidia_client is not None:
            seen_nv: list[str] = [config.secrets.nvidia_model]
            for fb in config.ai.fallback_models:
                if fb and fb not in seen_nv:
                    seen_nv.append(fb)
            for m in seen_nv:
                nvidia_entries.append(("nvidia", nvidia_client, m, max(1, config.ai.max_images_per_item)))

        groq_entries: list[tuple[str, Any, str, int]] = []
        if g_client is not None:
            seen_gq: list[str] = [config.secrets.groq_model]
            for fb in config.ai.groq_fallback_models:
                if fb and fb not in seen_gq:
                    seen_gq.append(fb)
            for m in seen_gq:
                # Groq free tier for qwen3.8-27b has a 7,000 ITPM cap -> limit to 2 images (~4.8k tokens)
                max_imgs = (
                    min(2, max(1, config.ai.max_images_per_item))
                    if "qwen" in m.lower()
                    else min(5, max(1, config.ai.max_images_per_item))
                )
                groq_entries.append(("groq", g_client, m, max_imgs))

        if config.ai.primary_provider.strip().lower() == "groq":
            self._backends = groq_entries + nvidia_entries
        else:
            self._backends = nvidia_entries + groq_entries

        if not self._backends:
            raise ValueError("At least one of NVIDIA_API_KEY or GROQ_API_KEY is required for Vision analysis.")

    def precheck_item(self, item: VintedItem) -> VisionPreCheckResult:
        """Stage 2: Fast anti-reseller & vibe/fit check before spending Tavily search credits."""
        prompt = self._build_precheck_prompt(item)
        raw_text = self._call_vision_model(prompt=prompt, image_urls=self._select_images(item), max_tokens=900)
        data = extract_json_object(raw_text)
        return VisionPreCheckResult.model_validate(data)

    def final_evaluate_item(
        self,
        item: VintedItem,
        precheck: VisionPreCheckResult,
        research: TavilyResearchResult,
    ) -> FinalEvaluationResult:
        """Stage 3b: Full authenticity, fit, market price, lowball & seller-language negotiation draft."""
        prompt = self._build_final_prompt(item, precheck, research)
        raw_text = self._call_vision_model(prompt=prompt, image_urls=self._select_images(item), max_tokens=1400)
        data = extract_json_object(raw_text)
        result = FinalEvaluationResult.model_validate(data)
        if result.suggested_lowball_eur >= item.price_eur:
            clamped = max(1.0, round(item.price_eur * 0.8))
            result = result.model_copy(update={"suggested_lowball_eur": float(clamped)})
        return result

    def _select_images(self, item: VintedItem) -> list[str]:
        limit = max(1, self.config.ai.max_images_per_item)
        return item.photo_urls[:limit]

    def _get_system_role(self) -> str:
        return self.config.prompts.system_role.strip() or DEFAULT_SYSTEM_ROLE

    def _get_vibe_criteria(self) -> str:
        return self.config.prompts.vibe_and_fit_criteria.strip() or VIBE_AND_FIT_CRITERIA

    def _get_authenticity_criteria(self) -> str:
        return self.config.prompts.authenticity_criteria.strip() or AUTHENTICITY_CRITERIA

    def _get_private_seller_criteria(self) -> str:
        return self.config.prompts.private_seller_criteria.strip() or PRIVATE_SELLER_CRITERIA

    def _call_vision_model(self, prompt: str, image_urls: list[str], max_tokens: int) -> str:
        last_transient: Exception | None = None
        system_role = self._get_system_role()
        for idx, (provider, client, model_id, max_imgs) in enumerate(self._backends):
            content: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": url}} for url in image_urls[:max_imgs]
            ]
            content.append({"type": "text", "text": prompt})

            kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_role},
                    {"role": "user", "content": content},
                ],
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": max_tokens,
            }
            if provider == "nvidia":
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

            try:
                response = client.chat.completions.create(**kwargs)
                msg_content = response.choices[0].message.content
                if isinstance(msg_content, list):
                    text_parts = [p.get("text", "") for p in msg_content if isinstance(p, dict)]
                    return "\n".join(text_parts)
                return str(msg_content or "")
            except (RateLimitError, InternalServerError, APITimeoutError, NotFoundError) as exc:
                last_transient = exc
                if idx + 1 < len(self._backends):
                    next_prov, _, next_model, _ = self._backends[idx + 1]
                    logger.warning(
                        "Vision backend %s/%s failed (%s) — falling back to %s/%s",
                        provider,
                        model_id,
                        type(exc).__name__,
                        next_prov,
                        next_model,
                    )
                    continue

        raise AITransientError(f"All vision backends failed with transient error: {last_transient}") from last_transient

    def _build_precheck_prompt(self, item: VintedItem) -> str:
        item_type = self.config.bot.item_type
        model_example = self.config.prompts.model_guess_example
        return f"""Prüfe dieses Vinted-Inserat ({item_type}) anhand der beigefügten Fotos und Metadaten.

=== INSERAT ===
Titel: {item.title}
Marke: {item.brand_title} (ID: {item.brand_id})
Preis: {item.price_eur:.2f} EUR
Größe: {item.size_title}
Zustand: {item.status_label}
Verkäufer: {item.seller_login} (Artikelanzahl: {item.seller_item_count}, Land: {item.seller_country_code}, Locale: {item.seller_language_hint})
Beschreibung:
{item.description[:1500]}

=== 1. PRIVATVERKÄUFER-CHECK (ANTI-RESELLER) ===
{self._get_private_seller_criteria()}

=== 2. VIBE- & STILANALYSE (SCORE 1-10) ===
{self._get_vibe_criteria()}
WICHTIG: Liegt mindestens EIN Ausschlusskriterium vor, muss `vibe_score` zwingend <= 4 sein und das Kriterium in `disqualified_criteria` genannt werden.

=== 3. MASSE & SPRACHE ===
Extrahiere alle im Text oder auf Fotos sichtbaren Maße in cm (z. B. height_cm, width_cm oder relevante Artikelmaße), falls vorhanden.
Bestimme die Sprache des Verkäufers als genau eines von: "DE", "FR", "IT", "NL" (anhand von Titel, Beschreibung und Land).

Gib EXAKT folgendes JSON zurück:
{{
  "is_private_seller": true/false,
  "private_seller_reason": "Kurze Begründung auf Deutsch (1 Satz)",
  "vibe_score": 1-10,
  "disqualified_criteria": ["..."],
  "vibe_summary": "Kurze Begründung zu Form, Material, Veredelung und Stil auf Deutsch (1-2 Sätze)",
  "detected_model_guess": "Vermutetes genaues Modell ({model_example}), sonst leer",
  "extracted_measurements_cm": {{}},
  "missing_key_measurements": true/false,
  "seller_language": "DE" | "FR" | "IT" | "NL"
}}"""

    def _build_measurements_section(self) -> str:
        m = self.config.measurements
        if m.enabled and m.targets:
            lines = [f"2. PASSFORM-ABGLEICH (WUNSCHMASSE, Toleranz ca. +/- {m.tolerance_cm} cm):"]
            for label, val in m.targets.items():
                lines.append(f"- {label}: {val} cm")
            lines.append(
                "Fehlen Maße, schätze realistisch anhand von Marke + Größe + Schnitt ein, ob der Artikel passen könnte, und setze `missing_measurements: true`."
            )
            return "\n".join(lines)
        return (
            "2. PASSFORM- & PROPORTIONS-CHECK:\n"
            "Prüfe visuell, ob die Passform (Erwachsenengröße / One-Size, keine Kindergröße, gesuchte Form & Proportionen laut Stilanalyse) stimmt. "
            "Setze `fit_compatible: false`, wenn es offensichtlich eine Kinder-/Babygröße ist oder die geforderte Form nicht passt. "
            "Setze `missing_measurements: true` nur, wenn Größe oder Passform unklar sind."
        )

    def _build_final_prompt(
        self,
        item: VintedItem,
        precheck: VisionPreCheckResult,
        research: TavilyResearchResult,
    ) -> str:
        item_type = self.config.bot.item_type
        p = self.config.pricing
        measurements_block = self._build_measurements_section()
        missing_q = self.config.prompts.missing_measurements_question
        score_hint = self.config.prompts.overall_score_hint

        return f"""Führe die finale Snipe-Bewertung für diesen Artikel ({item_type}) durch (inkl. Fake-Check, Passform-Check, Preis-Analyse und Verhandlungsnachricht).

=== INSERAT ===
Titel: {item.title}
Marke: {item.brand_title}
Preis: {item.price_eur:.2f} EUR
Größe: {item.size_title}
Zustand: {item.status_label}
Verkäufer-Sprache (erkannt): {precheck.seller_language}
Beschreibung:
{item.description[:1500]}

=== VORAB-ERGEBNIS (STAGE 2) ===
Privatverkäufer: {precheck.is_private_seller} ({precheck.private_seller_reason})
Vibe-Score: {precheck.vibe_score}/10 ({precheck.vibe_summary})
Modell-Vermutung: {precheck.detected_model_guess}
Extrahierte Maße: {json.dumps(precheck.extracted_measurements_cm, ensure_ascii=False)}

=== TAVILY WEB-RECHERCHE ===
Markenspezifische Fake-Check-Hinweise:
{research.brand_fake_markers or "Keine zusätzlichen Web-Treffer."}

Marktpreis- & Neupreis-Recherche:
{research.market_price_summary or "Keine zusätzlichen Web-Treffer."}

=== PRÜFKRITERIEN ===
1. FAKE-CHECK:
{self._get_authenticity_criteria()}
Nutze zusätzlich die markenspezifischen Tavily-Hinweise oben. Bewerte `fake_risk` als "low", "medium" oder "high".

{measurements_block}

3. PREIS-CHECK & LOWBALL-STRATEGIE:
- Ziel-Kaufpreis: {p.target_price_min_eur:.0f}–{p.target_price_max_eur:.0f} EUR
- Bestimme realistischen Marktwert (`estimated_market_value_eur`) und einen klugen, freundlichen Lowball-Einstiegspreis (`suggested_lowball_eur`, i. d. R. 25–40 % unter Listenpreis bzw. im Zielbereich, niemals höher als der Listenpreis).

4. VERHANDLUNGSNACHRICHT:
- Schreibe eine kurze, natürliche, freundliche, direkt kopierbare Nachricht in der Sprache des Verkäufers ({precheck.seller_language}: DE, FR, IT oder NL).
- Enthält den Preisvorschlag (`suggested_lowball_eur` EUR).
- {missing_q}
- Kein KI-Klang, lockerer privater Vinted-Ton (2–3 kurze Sätze).

5. OVERALL SCORE (1-10):
- Nur Top 5–10 % der Inserate sollen >= 8 bekommen ({score_hint}).

Gib EXAKT folgendes JSON zurück:
{{
  "overall_score": 1-10,
  "vibe_score": 1-10,
  "is_private_seller": true/false,
  "private_seller_summary": "1 kurzer Satz auf Deutsch",
  "fake_risk": "low" | "medium" | "high",
  "fake_check_summary": "1-2 kurze Sätze auf Deutsch zu Verarbeitung, Logo, Etiketten",
  "fit_compatible": true/false,
  "fit_summary": "1-2 kurze Sätze auf Deutsch zu Passform, Proportionen oder Maßen",
  "missing_measurements": true/false,
  "estimated_market_value_eur": 35.0,
  "suggested_lowball_eur": 12.0,
  "price_summary": "1 kurzer Satz auf Deutsch zu Marktwert & Deal-Potenzial",
  "seller_language": "DE" | "FR" | "IT" | "NL",
  "negotiation_message": "Fertige kopierbare Nachricht in Verkäufersprache",
  "vibe_summary": "1-2 kurze Sätze auf Deutsch"
}}"""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM output (handles <think> tags and code fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)
