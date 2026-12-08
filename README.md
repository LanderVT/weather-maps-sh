# Sneeuwhoogte — regionale zooms en ICON-D2 sneeuwdetail

Deze update is gebaseerd op de laatste snelle PNG-versie (weerkaarten_optimalisatie_png.zip), niet op de oudere versie zonder caching.

## Installatie
1. Upload de zeven .py-bestanden uit deze ZIP naar de hoofdmap van LanderVT/weather-maps-sh. Overschrijf zes bestaande bestanden; icon_d2_snow_detail.py is nieuw.
2. Vervang de inhoud van de bestaande productieworkflow onder .github/workflows/ door workflow_optimized.yml. Maak geen tweede actieve workflow.
3. Behoud alle overige bestanden, weather_cache.py, het logo en de regionale tabelscripts. Start een handmatige run.

## Standaardinstellingen
- Hybrid: alps, alps_west, alps_east. Alle producten, inclusief sneeuw op de grond. Uitsneden uit exact dezelfde berekende numerieke velden, dus geen extra modeldownloads voor die uitsneden. Bij drie dagvensters 24 kaarten (was 8).
- GFS: alps, full, alps_west, alps_east, 7 dagvensters. 13 kaarten per regio, dus 52 in totaal. GFS_GROUND_SNOW blijft 0. Het Benelux-domein gebruikt zijn eigen DEM; west/oost zijn uitsneden uit het Alpenrooster.
- ECMWF: 80 kaarten, ongewijzigd.
- ICON-D2: de bestaande SnowDays_ICON-D2.py (zoals binnen Hybrid) berekent de sneeuwval op het 0.008 graden DEM met een hoogteafhankelijke neerslagfactor, nattebol-sneeuwgrens en variabele dichtheid. De 3-uurs neerslag/sneeuwvelden worden naar rato van overlap gesommeerd voor de bestaande lokale dagvensters. Geen sneeuwdekproduct toegevoegd. De kaarten en sneeuwtabellen gebruiken dezelfde numerieke velden en hoogtes. De sneeuwvalhoeveelheden kunnen daarom verschillen van de oude DWD SNOW_GSP/SNOW_CON kaart (vaste dichtheid). De vorstgrens, sneeuwgrens en temperatuurvelden zelf blijven ongewijzigd, op hun eigen modelrooster. Het 0.02 graden tussenrooster voor native DWD blijft behouden: een fijnere nearest-neighbour interpolatie zou geen extra meteorologische informatie opleveren. De fijnere sneeuwkaart is een topografisch gedownscaled product, geen modelrun met hogere native resolutie.
- ICON-D2 fallback: wanneer de extra velden voor de DEM-berekening ontbreken of die berekening faalt, wordt het originele DWD-sneeuwveld gebruikt. Dit is zichtbaar in de log en de website. Alleen actief voor ICON_D2_AREAS=alps, zoals in de productie-YAML. ICON_D2_DEM_DOWNSCALE=0 zet de oorspronkelijke berekening terug.
- PNG, datacache, terrein-/reliëfcache, ECMWF/GFS bundle-cache, ICON-D2 kaartcache en timinglogs blijven behouden. De extra zooms op 150 DPI. De bestaande automatische PNG-compressie boven 650 MB en sitegroottebeveiliging blijven actief.

## Controle
Zoek in de GitHub-log naar Hybrid OK, GFS OK: 52 standalone forecast maps, ICON-D2 DEM downscaling, snowfall=dem_downscaled, Website: ok, TIMING en CACHE HIT. Een fallback toont snowfall=native_snowfall. Verwacht mogelijk een langere eerste run: gewijzigde code en YAML veranderen de cache-sleutels. De extra kaartgeneratie kost ook tijd. De werkelijke looptijd, datadownloads, bestandsgrootte en rendering moeten worden getest op GitHub.

Offline uitgevoerd: syntaxiscontrole, bestaande integratie-/optimalisatietests, tests van de nieuwe ICON-D2 tijdvensters, DEM- en fallbackbranches, Hybrid regio's, bestaande tabel self-test en dubbele uitvoering van enable_alpine_capture.py in een tijdelijke checkout. Geen live GRIB-downloads of echte Cartopy-kaarten getest in deze omgeving.
