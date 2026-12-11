"""Stage 2 & 3b: NVIDIA 3.5 VL vision & structured evaluation for Men's Jeans."""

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
    "Die gesuchte Stilrichtung entspricht der Jugend- und Straßenmode der späten 1990er- und "
    "frühen 2000er-Jahre aus dem Umfeld der Rollbrett- und alternativen Jugendkultur und zeichnet "
    "sich durch eine schwere, nach unten verbreiterte Beinsilhouette aus festem Baumwollköper aus. "
    "Geometrisch verfügt die Hose über eine niedrige bis sehr niedrige Bundhöhe mit kurzer vorderer "
    "Schrittnaht, sodass der Bund auf oder knapp unterhalb der Hüftknochen sitzt. Der Beinverlauf "
    "ist von der Hüfte bis zum Knie locker anliegend bis mäßig weit geschnitten und fällt ab dem "
    "Knie gerade ab oder weitet sich deutlich zu einem ausgestellten Stiefelschnitt, wobei die "
    "Saumöffnung mindestens so breit wie der Kniebereich, meist jedoch sichtbar breiter ist. Durch "
    "die Überlänge staut sich der untere Stoffbereich in mehreren waagerechten Falten auf dem "
    "Schuhwerk und bedeckt Teile des Fußrückens sowie der Ferse. Farblich dominieren Mittel- bis "
    "Dunkelblau sowie ausgewaschenes Anthrazitgrau, häufig überlagert von einem gelblichen, "
    "grünlichen oder bräunlichen Grauschleier als künstliche Verschmutzungstönung. Die Oberfläche "
    "zeigt ausgeprägte, kontrastreiche Sitzfalten-Ausbleichungen im Hüft- und Schrittbereich, "
    "großflächige Aufhellungen an Oberschenkelmitte und Knien sowie waagerechte Faltenmuster in "
    "den Kniekehlen. Ergänzt wird dies oft durch Querrisse an Oberschenkeln, Knien oder "
    "Gesäßtaschen mit intakten, hellen Querfäden sowie abgeriebene, leicht ausgefranste oder "
    "diagonal verzogene Saumkanten; die Ziernähte bleiben in Dunkelblau, Grau oder gedämpftem "
    "Ocker unauffällig und kontrastarm. Für die automatisierte Bilderkennung gilt eine Hose sofort "
    "als nicht passend, sobald eines der folgenden Ausschlusskriterien vorliegt: ein hoher Bund "
    "über dem Bauchnabel, ein hautenger Schnitt an Wade und Knöchel, ein nach unten zulaufender "
    "Karottenschnitt, eine verkürzte knöchelfreie Länge, eine vollständig einfarbige und "
    "gleichmäßige Färbung ohne Ausbleichungen oder Abrieb, reine Weiß-, Pastell- oder grelle "
    "Buntfärbungen, ein dünner oder stark elastischer Stoff mit hohem Elasthan-Anteil sowie stark "
    "glänzende Beschichtungen, großflächige Aufdrucke, Stickereien oder aufgesetzte Seitentaschen "
    "im Frachthosen-Schnitt."
)

AUTHENTICITY_CRITERIA = (
    "Die visuelle Echtheitsprüfung einer Marken-Jeanshose basiert auf vier objektiv messbaren "
    "Kriterien: dem Nahtbild, den Metallbeschlägen, der Typografie sowie der Stoff- und "
    "Gesamtgeometrie. Originale zeigen streng parallel geführte Doppelsteppnähte mit konstanter "
    "Stichdichte, gleichmäßiger Garnstärke, dicht gesetzten Verriegelungsnähten an "
    "Belastungspunkten sowie sauber abgeschlossenen Webkanten oder engmaschigen "
    "Überwendlichnähten im Innenbein und einem charakteristischen Kettenstich am unteren Saum. "
    "Bundknöpfe, Nieten und Reißverschluss-Schieber weisen tiefe, exakt zentrierte Prägungen ohne "
    "Gussnähte oder Beschichtungsfehler auf, wobei die Rückseite des Bundknopfes meist gestanzte "
    "Werkscodes trägt, die mit den logisch konsistenten Seriennummern auf den gestochen scharf "
    "gedruckten, fehlerfreien Pflegeetiketten übereinstimmen. Gewebte Markenetiketten und der "
    "rückseitige Bundaufnäher zeichnen sich durch präzise Konturen ohne lose Verbindungsfäden aus, "
    "während das Baumwollgewebe eine durchgehende diagonale Köperbindung mit weichen, anatomisch "
    "platzierten Ausbleichungen sowie exakt achsensymmetrisch positionierte Gesäßtaschen und "
    "deckungsgleiche Zierstickereien zeigt."
)

PRIVATE_SELLER_CRITERIA = (
    "Nur echte Privatverkäufer durchlassen: Typische, unperfekte Alltags-/Handyfotos "
    "(z. B. auf Bett, Teppich, Holzboden, Kleiderbügel, leicht ungleichmäßiges Tageslicht), "
    "offensichtlich privater Verkauf (z. B. Fehlkauf, Schrankleiche oder ungetragen mit Etikett). "
    "Reseller STRIKT aussortieren: Professionelle Flatlays (z. B. auf Beton-/Steinboden, "
    "Studiobeleuchtung, perfekt symmetrisch drapiert/bearbeitet, entfernter Hintergrund, "
    "Wasserzeichen, professionelle Vintage-Shop-Ästhetik) oder offensichtliche gewerbliche "
    "Reseller-Accounts/Texte ('Vintage Archive', 'Curated', 'Y2K Grunge Opium Archive' Spam-Tags)."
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
                max_imgs = min(2, max(1, config.ai.max_images_per_item)) if "qwen" in m.lower() else min(5, max(1, config.ai.max_images_per_item))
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

    def _call_vision_model(self, prompt: str, image_urls: list[str], max_tokens: int) -> str:
        last_transient: Exception | None = None
        for idx, (provider, client, model_id, max_imgs) in enumerate(self._backends):
            content: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": url}} for url in image_urls[:max_imgs]
            ]
            content.append({"type": "text", "text": prompt})

            kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Du bist ein extrem strenger, analytischer Denim- & Vintage-Jeans-Scout. "
                            "Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt ohne Markdown-Text drumherum."
                        ),
                    },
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
        return f"""Prüfe dieses Vinted-Herren-Jeans-Inserat anhand der beigefügten Fotos und Metadaten.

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
{PRIVATE_SELLER_CRITERIA}

=== 2. VIBE- & FIT-CHECK (SCORE 1-10) ===
{VIBE_AND_FIT_CRITERIA}
WICHTIG: Liegt mindestens EIN Ausschlusskriterium vor, muss `vibe_score` zwingend <= 4 sein und das Kriterium in `disqualified_criteria` genannt werden.

=== 3. MASSE & SPRACHE ===
Extrahiere alle im Text oder auf Fotos sichtbaren Maße in cm (z. B. waist_cm, front_rise_cm, hip_cm, thigh_cm, outseam_cm, knee_cm, inseam_cm, hem_cm).
Bestimme die Sprache des Verkäufers als genau eines von: "DE", "FR", "IT", "NL" (anhand von Titel, Beschreibung und Land).

Gib EXAKT folgendes JSON zurück:
{{
  "is_private_seller": true/false,
  "private_seller_reason": "Kurze Begründung auf Deutsch (1 Satz)",
  "vibe_score": 1-10,
  "disqualified_criteria": ["..."],
  "vibe_summary": "Kurze Begründung zu Fit, Waschung und Stil auf Deutsch (1-2 Sätze)",
  "detected_model_guess": "Vermutetes genaues Jeans-Modell (z. B. 'Levi's 517 Bootcut' oder 'Diesel Zatiny'), sonst leer",
  "extracted_measurements_cm": {{"waist_cm": 42.0}},
  "missing_key_measurements": true/false,
  "seller_language": "DE" | "FR" | "IT" | "NL"
}}"""

    def _build_final_prompt(
        self,
        item: VintedItem,
        precheck: VisionPreCheckResult,
        research: TavilyResearchResult,
    ) -> str:
        m = self.config.measurements
        p = self.config.pricing
        return f"""Führe die finale Snipe-Bewertung für diese Herren-Jeans durch (inkl. Fake-Check, Passform-Abgleich, Preis-Analyse und Verhandlungsnachricht).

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
{AUTHENTICITY_CRITERIA}
Nutze zusätzlich die markenspezifischen Tavily-Hinweise oben. Bewerte `fake_risk` als "low", "medium" oder "high".

2. PASSFORM-ABGLEICH (WUNSCHMASSE, Toleranz ca. +/- {m.tolerance_cm} cm):
- Bundweite (einfach): {m.waist_cm} cm
- Leibhöhe vorne (Front Rise): {m.front_rise_cm} cm
- Hüftweite (einfach): {m.hip_cm} cm
- Oberschenkelweite (einfach): {m.thigh_cm} cm
- Gesamtlänge / Außenbeinlänge: {m.outseam_cm} cm
- Knieweite (einfach): {m.knee_cm} cm
- Innenbeinlänge (Schrittlänge): {m.inseam_cm} cm
- Fußweite / Saumweite (einfach): {m.hem_cm} cm
Fehlen Maße, schätze realistisch anhand von Marke + Größe + Schnitt ein, ob die Hose passen könnte, und setze `missing_measurements: true`.

3. PREIS-CHECK & LOWBALL-STRATEGIE:
- Ziel-Kaufpreis: {p.target_price_min_eur:.0f}–{p.target_price_max_eur:.0f} EUR
- Bestimme realistischen Marktwert (`estimated_market_value_eur`) und einen klugen, freundlichen Lowball-Einstiegspreis (`suggested_lowball_eur`, i. d. R. 25–40 % unter Listenpreis bzw. im Bereich 18–30 EUR, niemals höher als der Listenpreis).

4. VERHANDLUNGSNACHRICHT:
- Schreibe eine kurze, natürliche, freundliche, direkt kopierbare Nachricht in der Sprache des Verkäufers ({precheck.seller_language}: DE, FR, IT oder NL).
- Enthält den Preisvorschlag (`suggested_lowball_eur` EUR).
- Wenn Maße fehlen (`missing_measurements == true`), füge eine kurze, höfliche Frage nach Bundweite (einfach) und Beinöffnung/Saumweite hinzu.
- Kein KI-Klang, lockerer privater Vinted-Ton (2–3 kurze Sätze).

5. OVERALL SCORE (1-10):
- Nur Top 5–10 % der Inserate sollen >= 8 bekommen (echter Privatverkäufer + starker 90s/Y2K-Skate/Bootcut-Vibe + kein Fake-Risiko + plausible Passform + gutes Preis-Potenzial).

Gib EXAKT folgendes JSON zurück:
{{
  "overall_score": 1-10,
  "vibe_score": 1-10,
  "is_private_seller": true/false,
  "private_seller_summary": "1 kurzer Satz auf Deutsch",
  "fake_risk": "low" | "medium" | "high",
  "fake_check_summary": "1-2 kurze Sätze auf Deutsch zu Nähten, Hardware, Etiketten",
  "fit_compatible": true/false,
  "fit_summary": "1-2 kurze Sätze auf Deutsch zu Maßen oder Größen-Einschätzung",
  "missing_measurements": true/false,
  "estimated_market_value_eur": 65.0,
  "suggested_lowball_eur": 24.0,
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
