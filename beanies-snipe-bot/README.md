# Vinted Beanies Snipe Bot

Vollständiger Klon des Vinted-Snipe-Bots (identische 4-Stufen-Architektur mit `curl_cffi`, **NVIDIA 3.5 VL / Groq**, **Tavily Websearch** und **Telegram-Alerts**), vorkonfiguriert für **umschlaglose 90s/Y2K-Beanies / Strickmützen** deiner 30 Zielmarken.

## Vorkonfigurierte Einstellungen (`config.yaml`)
- **Vinted-Kataloge:** `2934` & `2964` (Beanies Herren & Damen)
- **30 Zielmarken:** DC Shoes (`518`, `13155`), éS Footwear (Name-Fallback), Etnies (`1391`), Emerica (`48107`), Burton (`11469`), Analog (`16201`), Forum (`276551`), Special Blend (`4197`), 686 (`76216`), Zoo York (`10401`), Oakley (`13197`), Fox Racing (`24693`, `3149`), Alpinestars (`34867`), Shift Racing (`271883`), Dainese (`6955`), S&M Bikes (Name-Fallback), Y-3 / Yohji Yamamoto (`117012`, `6397426`, `200474`), Evisu (`214088`), X-Large (`335975`), Descente (`274766`), Phenix (`291763`), Goldwin (`330213`), Salomon (`15457`), Mammut (`209084`), Rossignol (`19387`), Helly Hansen (`43589`), Diesel (`161`), Emporio Armani / EA7 (`1441`, `6036597`), Maharishi (`326054`), Umbro (`8715`).
- **Stilanalyse-Prompt:** Exakt nach deinen Vorgaben (umschlaglos, bündige Schädelform 1:1 bis 1,2:1, Feinstrick/Rippstrick/Waffelmuster, Einstrickmuster/Druck/Stickerei, strikte Ausschlusskriterien gegen Umschlag, Bommel, Slouchy, Grobstrick, Webetiketten/Patches).
- **Zustand:** Standardmäßig `[6, 1, 2]` (Neu mit Etikett, Neu ohne Etikett, Sehr gut) — in `config.yaml` jederzeit auf `[6]` einschränkbar.

## Schnellstart (PowerShell)

```powershell
cd beanies-snipe-bot

# Optional: eigenes .venv oder das .venv aus dem Hauptordner nutzen:
..\.venv\Scripts\Activate.ps1

# 1. Bestehende Inserate seeden (damit ab sofort nur brandneue Beanies gemeldet werden):
$env:PYTHONPATH = "src"
python -m vinted_snipe.main --seed-only

# 2. Einmaliger Testlauf ohne Telegram-Versand:
python -m vinted_snipe.main --once --dry-run

# 3. Dauerhafter Betrieb:
python -m vinted_snipe.main
```

> **Tipp:** Falls du für Beanies einen eigenen Telegram-Chat oder -Bot nutzen willst, passe einfach `TELEGRAM_BOT_TOKEN` und `TELEGRAM_CHAT_ID` in `beanies-snipe-bot/.env` an.

## Tests ausführen

```powershell
pytest -v
```
