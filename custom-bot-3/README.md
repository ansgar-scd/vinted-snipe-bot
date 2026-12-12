# Vinted Snipe Bot (MVP: Herren-Jeans)

Extrem schlanker, kostenloser Vinted-Snipe-Bot für Herren-Jeans (90s/Y2K Skate & Bootcut Vibe) mit **NVIDIA 3.5 VL**, **Tavily Websearch** und **Telegram-Benachrichtigungen**.

> **Account-Sicherheit:** Der Bot führt **keinerlei** automatische Angebote, Käufe oder Chats auf Vinted aus. Er meldet ausschließlich die besten ~5–10 % der Inserate per Telegram inklusive fertiger, direkt kopierbarer Verhandlungsnachricht in der Sprache des Verkäufers (DE/FR/IT/NL).

---

## Architektur & 4-Stufen-Filter-Trichter

1. **Zentrales Polling (0 € / kein Browser-Overhead):**
   - Pollt direkt den internen Katalog-Endpoint (`/api/v2/catalog/items`, `catalog_ids=257`, `order=newest_first`) per `curl_cffi` mit Browser-TLS-Fingerprinting (`chrome131`), Cookie-/Session-Recycling, zufälligem Jitter und Backoff bei `401/403/429`.
   - Läuft standardmäßig kostenlos über deine eigene Home-IP (z. B. PC, Laptop oder Raspberry Pi).
   - Lokale SQLite-Deduplizierung (`data/vinted_snipe.db`) verhindert jede Doppelverarbeitung.
2. **Stufe 1 – Lokaler Vorfilter (0 €):**
   - Filtert lokal nach deiner `brand_ids`-Liste (`config.yaml`), Maximalpreis, Zustand (ausschließlich `Neu mit Etikett`, `status_ids[]=6`), Verkäufer-Volumen und mehrsprachiger Mängel-/Fake-Blacklist (DE, FR, IT, NL).
3. **Stufe 2 – KI-Privatverkäufer- & Vibe-Vorprüfung (NVIDIA 3.5 VL):**
   - Sortiert Reseller-Flatlays (Betonboden, Studio-Licht, Archive-Spam) strikt aus und lässt nur echte Privatverkäufer durch.
   - Bewertet Silhouette, Bundhöhe, Waschung und Ausschlusskriterien (Score 1–10). Erst ab Score `≥ 7` wird Tavily abgefragt (spart Free-Tier-Credits).
4. **Stufe 3 – Deep Fake-Check, Passform & Preis-Check (Tavily + NVIDIA 3.5 VL):**
   - **Tavily:** Recherchiert markenspezifische Fake-Kennzeichen (30 Tage lokal in SQLite gecacht) sowie Modell-, Neu- und Marktpreise.
   - **NVIDIA 3.5 VL:** Prüft Nähte, Hardware, Typografie und Stoffgeometrie, gleicht die Maße gegen deine Wunschmaße (`42 / 28 / 53 / 29 / 110 / 22 / 80 / 23 cm`) ab, bestimmt Ziel- & Lowball-Preis (`25–35 €` Zielbereich) und formuliert die Nachricht in Verkäufersprache.
5. **Stufe 4 – Telegram-Alert (nur Top-Treffer, Score `≥ 8/10`):**
   - Produktfoto + Direktlink, kompakte Begründung, Lowball-Vorschlag und kopierbarer `<pre>`-Nachrichtenblock (inkl. Frage nach Bundweite & Beinöffnung, falls Maße fehlen).

---

## Schnellstart (Lokal / Home-IP)

### 1. Repository einrichten & Abhängigkeiten installieren
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]"
```

### 2. Secrets konfigurieren
Kopiere `.env.example` zu `.env` und trage deine Keys ein:
```bash
cp .env.example .env
```

Benötigte Umgebungsvariablen (auch als **GitHub Repository Secrets** hinterlegbar):
- `NVIDIA_API_KEY` – API-Key von [build.nvidia.com](https://build.nvidia.com) (Standardmodell: `nvidia/nemotron-3.5-super-vl-120b-a12b`, anpassbar via `NVIDIA_MODEL`)
- `TAVILY_API_KEY` – API-Key von [app.tavily.com](https://app.tavily.com)
- `TELEGRAM_BOT_TOKEN` – Bot-Token von `@BotFather`
- `TELEGRAM_CHAT_ID` – Deine Chat-ID (z. B. über `@userinfobot`)

### 3. `brand_ids` & Filter in `config.yaml` anpassen
Öffne auf Vinted.de die Suche nach Herren-Jeans, wähle deine Wunschmarken aus und lies die Zahlen aus der URL ab:
`https://www.vinted.de/catalog?catalog[]=257&brand_ids[]=10&brand_ids[]=45`
Trage die IDs unter `filters.brand_ids` in `config.yaml` ein.

### 4. Erster Start (empfohlen: zuerst bestehende Inserate seeden)
```bash
# Markiert aktuelle Katalog-Einträge als gesehen, damit du ab sofort nur brandneue Treffer erhältst:
python -m vinted_snipe.main --seed-only

# Einmaliger Testlauf ohne Telegram-Versand:
python -m vinted_snipe.main --once --dry-run

# Dauerhafter Betrieb:
python -m vinted_snipe.main
```

---

## Optional: Betrieb mit Docker (z. B. Raspberry Pi / Homeserver)

```bash
docker build -t vinted-snipe-bot .
docker run -d --name vinted-snipe-bot --restart unless-stopped \
  --env-file .env \
  -v $(pwd)/config.yaml:/app/config.yaml:ro \
  -v $(pwd)/data:/app/data \
  vinted-snipe-bot
```

---

## Tests ausführen

```bash
pytest -v
```
