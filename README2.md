# Sneeuwhoogte-afwijking in de Alpen: 9 december, 2021–2026

**Wat het uitvoert:** (1) een eerste directe sneeuwhoogtevergelijking tussen historische ICON-D2 en S3M-Alps, en (2) zes kaarten van de sneeuwhoogteafwijking op 9 december t.o.v. de S3M-Alps-klimatologie 1991–2020. Kaarten worden zowel in **%** als in **cm** gemaakt, plus twee vergelijkingsfiguren (3 × 2 panelen).

## Wetenschappelijke aanpak

- **2021–2025:** historische sneeuwhoogte uit **S3M-Alps_HS** (500 m), geaggregeerd naar ca. 2–3 km. Deze vijf anomaliekaarten gebruiken dezelfde sneeuwreanalyse als de 1991–2020-referentie.
- **2026:** **DWD ICON-D2 `H_SNOW`** rond 9 december 2026, geaggregeerd naar hetzelfde rooster en vergeleken met S3M-Alps 1991–2020. Dit is een **voorlopige, gemengde-modelafwijking**, geen volledig gevalideerde anomalie. De 2026-kaart wordt expliciet als zodanig gemarkeerd.
- **Klimatologie:** rekenkundig gemiddelde van sneeuwhoogte op exact **9 december** in 1991–2020 (30 jaren). Alleen gridcellen met ten minste 27 geldige jaren. Minimaal 20 cm normale sneeuwhoogte wordt vereist om percentages niet te laten exploderen.
- **Vergelijking:** 18 locaties, 21 dagen in december 2023–2025; ICON-D2-archief (Open-Meteo) versus S3M-Alps. Resultaten: bias, MAE, RMSE en correlatie, uitgesplitst per hoogte en plaats. Geen onafhankelijke stationsvalidatie.
- **Alle datums:** 9 december, 2021 / 2022 / 2023 / 2024 / 2025 / 2026.

Het S3M-product loopt tot **31 december 2025**; het historische ICON-D2-archief begint op **24 november 2022**. Deze modelreeksen zijn niet identiek. Een satelliet-/stationcontrole is vereist alvorens de 2026-kaart operationeel als feitelijke anomalie te presenteren.

## Makkelijkste uitvoering: GitHub Actions

Kopieer de vier bestanden naar een GitHub-repository en zet `compare_and_map_snow.yml` onder `.github/workflows/`.

Open vervolgens **Actions → Vergelijk ICON-D2 en maak 6 sneeuwkaarten → Run workflow**.

De outputs staan onder **Artifacts → alpine-snow-anomalies-and-validation**. De workflow draait **alleen handmatig** en heeft geen invloed op je uurlijkse weerkaarten. De historische S3M-berekeningen worden gecachet.

**Belangrijk:** de DWD OpenData-server bewaart ICON-D2-runs slechts tijdelijk. Om de 2026-kaart met precies 9 december te maken moet de workflow worden uitgevoerd wanneer de run van die dag nog beschikbaar is. Als dat niet lukt, worden de vijf S3M-kaarten alsnog gegenereerd en verschijnt `2026_DATA_MISSING.txt` in de resultaten.

## Lokaal (macOS/Linux)

```bash
python3 -m pip install -r requirements_snow_anomaly.txt
python3 validate_icon_d2_s3m.py --self-test
python3 alps_snow_anomaly.py --self-test
python3 validate_icon_d2_s3m.py --december-window --s3m-unit auto --output comparison_results
python3 alps_snow_anomaly.py --target-date 2026-12-09 --s3m-unit auto --output snow_anomaly_results
```

Als de COG's geen eenduidige metadata voor de eenheid bevatten, zal de code **stoppen** in plaats van te gokken. Controleer dan de bestandseenheid en gebruik `--s3m-unit m`, `cm` of `mm`.

## Bestandsinhoud van outputs

- `snow_anomaly_results/6_jaar_sneeuwhoogte_anomalie_pct.png`
- `snow_anomaly_results/6_jaar_sneeuwhoogte_anomalie_cm.png`
- `snow_anomaly_results/sneeuwhoogte_anomalie_pct_YYYY1209.png` (6 losse kaarten indien alle data beschikbaar)
- `snow_anomaly_results/sneeuwhoogte_anomalie_cm_YYYY1209.png` (6 losse kaarten)
- `snow_anomaly_results/statistics.json`, `source_audit.json`, `s3m_normal_1209_1991_2020.npz`
- `comparison_results/REPORT.txt`, `statistics.csv`, `pairs.csv`, `scatter.png`, `bias_by_site.png`

## Licenties en bronvermelding

S3M-Alps_HS © Eurac Research, CC BY-SA 4.0. Open-Meteo historical forecast data en DWD ICON-D2-data zijn derde-partijbronnen: controleer hun licentie-/toeschrijvingsregels voor publicatie op sneeuwhoogte.nl.

Bronnen: [Eurac S3M-Alps_HS](https://edp-portal.eurac.edu/discovery/S3M-Alps_HS); [Open-Meteo historische voorspellingen](https://open-meteo.com/en/docs/historical-forecast-api); [DWD ICON-D2 open data](https://opendata.dwd.de/weather/nwp/icon-d2/grib/).

**Status in deze ChatGPT-sessie:** code is uitsluitend getest met synthetische eenheidstests. Directe downloads van ruwe COG/GRIB via de uitvoeromgeving zijn geblokkeerd. Er zijn **geen echte modelverschillen of anomalieën berekend**. Dat kan alleen na het uitvoeren van de workflow met daadwerkelijke externe databestanden.
