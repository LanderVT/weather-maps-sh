# Sneeuwhoogte: middelgebergtes en Botrange

Gebaseerd op de laatste PNG-/zoom-/ICON-D2-update. Vervang alleen de vier
Python-bestanden in de hoofdmap van de GitHub-repository:

- `alpine_snow_tables.py`
- `weather_regions.py`
- `weather_cache.py`
- `run_ecmwf.py`

Geen aanpassing aan de bestaande YAML nodig. De huidige workflow moet
`ECMWF_AREAS` en `GFS_AREAS` met `full` bevatten, zoals in de laatste update.
Behoud alle andere bestanden, inclusief de ICON-D2-downscaling en Hybrid-zoom.

Onder Sneeuwtabellen komt een tweede tabel voor de Ardennen/Hoge Venen,
Sauerland, Vogezen en Zwarte Woud, met ECMWF en GFS (tot zeven dagen),
hoogtekeuze 400/600/800/1000/1200/1400 m (+/-100 m) en afronding op 1 cm.
De regio's zijn indicatieve polygonen en minimaal 15 geldige rastercellen
zijn vereist. Een streepje betekent onvoldoende data, niet nul sneeuw.
De totaalkolom gebruikt waar beschikbaar de echte per-pixel cumulatieve P25-P75.
De bestaande Alpentabellen blijven ongewijzigd (5 cm afronding).

Botrange vervangt Ovifat, met de coördinaten van het eigenlijke Signaal van
Botrange (6.09255 E, 50.50158 N). De naam krijgt prioriteit bij de kaartlabels.
De naam van het Benelux-domein vermeldt nu ook het Zwarte Woud.

De tabellen gebruiken de reeds berekende numerieke dagvelden van de `full`
kaarten. Geen extra downloads of extra kaartgeneratie nodig. Caches bewaren
voortaan zowel Alpen- als middelgebergte-snapshots; incomplete bundles worden
niet hergebruikt. Het bestaande cachebeleid blijft verder hetzelfde, dus de
eerste run kan trager zijn door gewijzigde cache-sleutels.

Offline: bestaande en nieuwe tabel-self-tests, PNG-cache, bundle-cache,
GFS zonder grondsneeuw, HTML-publicatie en compilatie geslaagd. Volledige
live-modelrun en kaartweergave nog te verifiëren op GitHub Actions.
