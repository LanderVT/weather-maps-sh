# ICON-EU voor Sneeuwhoogte.nl

Gebaseerd op de laatste versie met Hybrid/GFS-zooms, ICON-D2 DEM-downscaling, middelgebergtes en Botrange. Behoud alle overige bestanden.

1. Upload de 11 Python-bestanden uit deze ZIP naar de hoofdmap van de bestaande repository. Vervang bestanden met dezelfde naam. `SnowDays_ICON_EU.py`, `run_icon_eu.py` en `test_icon_eu.py` zijn nieuw.
2. Vervang de inhoud van je bestaande YAML in `.github/workflows/` door `workflow_optimized.yml` (maak geen tweede workflow).
3. Commit en voer de workflow uit.

## ICON-EU
- Afzonderlijk model, geen wijziging van Hybrid-gewichten.
- DWD native GRIB2 v1, hoofdcycli 00/06/12/18 UTC met +120 uur. Nieuwste complete hoofdcyclus; zesuurlijkse modelvelden; maximaal vijf UTC-kalenderdagen (eerste/laatste kunnen gedeeltelijk zijn), geen extrapolatie buiten +120 uur.
- Dezelfde sneeuwvalfractie, variabele dichtheid en hoogtecorrectie als de bestaande sneeuwmodellen; ICON-EU-specifieke orografische gladmaakschaal 0.10 graden. De native celvelden worden lineair geremapt naar een regionaal tussenrooster (0.04 graden) en daarna naar het DEM (Alpen 0.008, Benelux 0.012 graden). Het fijnere raster is downscaling, niet de effectieve modelresolutie.
- Alpen, Westelijke Alpen, Oostelijke Alpen en Benelux/Vogezen/Sauerland/Zwarte Woud. Maximaal 36 PNG-kaarten: vijf dagkaarten en vier cumulatieve kaarten per regio. Geen nieuwe-sneeuw-op-de-grond, temperatuur- of sneeuwgrenskaarten voor ICON-EU.
- Beide sneeuwtabellen gebruiken dezelfde numerieke velden als de kaarten. Alpen P25-P75 afgerond op 5 cm, middelgebergtes op 1 cm.
- Regionale .npz-velden per run en lead worden gedeeld tussen de twee basisgebieden en in de cache bewaard. Complete kaartbundels worden alleen hergebruikt bij dezelfde run, vensters en instellingen. Oude caches kunnen door gewijzigde sleutels vervallen bij de eerste run.
- PNG behouden; ICON-EU wordt als eerste weggelaten als de totale site te groot is voor de bestaande publicatielimiet. Bij timeout (25 minuten) of modelproblemen blijven de andere modellen publiceerbaar.

## Verificatie
Alle bestaande offline integratie-, optimalisatie- en tabeltests, nieuwe ICON-EU-tests en de capture-hook installatie zijn geslaagd. De YAML is syntactisch gevalideerd. De DWD v1 parameterlijst is online gecontroleerd. Er is nog geen live GRIB-decode of volledige GitHub-run uitgevoerd; echte bestandsbeschikbaarheid, rekentijd, kleurweergave en kaartgrootte moeten bij de volgende workflow worden geverifieerd.

Zoek in de logs op `ICON-EU v1 run`, `ICON_EU OK`, `TIMING icon_eu`, `ICON_EU CACHE HIT` en `Website: ok`. Controleer ook het aantal kaarten (maximaal 36) en beide regionale tabellen.
