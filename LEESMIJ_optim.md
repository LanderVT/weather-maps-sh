# Sneeuwhoogte – optimalisatie na succesvolle run #807

Deze update is een **incrementele vervanging** van de vorige werkende update
met Hybrid, ECMWF, ICON-D2, GFS en de regionale sneeuwtabellen. Er zijn geen
wijzigingen in de sneeuwfysica of de regionale indeling. De gewijzigde
bestanden zijn rechtstreeks gebaseerd op de vorige aangeleverde ZIP.

## Installatie
1. Pak het ZIP-bestand uit. Upload alle 13 `.py`-bestanden in de hoofdmap
   van `LanderVT/weather-maps-sh` en overschrijf de eerdere versies.
2. Vervang de huidige uurlijkse workflow in `.github/workflows/` door de
   inhoud van `workflow_optimized.yml`. Maak geen tweede actieve workflow.
   Behoud eventueel eigen instellingen uit je actuele workflow.
3. Laat alle andere Python-bestanden, tests en het logo staan.
4. Start de workflow handmatig. Laat daarna een volgende reguliere run
   afwerken: de eerste run bouwt de caches op, de volgende kan ze benutten.

## Wijzigingen
- GFS: 7 dagkaarten + 6 cumulatieve kaarten = 13 kaarten. Geen nieuwe sneeuw
  op de grond en geen berekening van smelten, inklinken en grondtemperaturen.
  `GFS_GROUND_SNOW: '1'` herstelt de 20 kaarten.
- ECMWF: alle 80 kaarten blijven, inclusief de vier kaartgebieden en
  sneeuw-op-de-grond. GFS blijft buiten Hybrid.
- ECMWF/GFS: de nieuwste complete bronrun wordt steeds gecontroleerd. Alleen
  wanneer run, exacte 6-uurs dagvensters, code, bibliotheekversies en
  instellingen gelijk zijn, wordt de complete set kaarten hergebruikt.
  Ook de regionale JSON/NPZ-rasterbijlagen worden teruggezet. Een ontbrekend
  bestand of gewijzigde tijdvensters betekent een nieuwe berekening.
- ICON-D2: de uurafhankelijke sneeuwvensters blijven actueel. Per-kaart
  hergebruik op basis van numerieke velden en tijdvenster, vooral voor
  sneeuwgrens, vorstgrens en temperatuur. Bij dezelfde run worden de
  opgeslagen GRIB-bestanden waar mogelijk gebruikt. Hybrid wordt elke
  workflow opnieuw berekend; bestaande modelbestanden worden hergebruikt.
- Downloadcache: permanente DEM/ESRI/Cartopy-bestanden en een begrensde
  rolling cache voor meteorologische data (1000 MB aan raw bestanden,
  maximaal 30 uur oude runs waar de timestamp herkenbaar is) en 500 MB
  gerenderde kaarten, plus de laatste volledige ECMWF/GFS bundels.
  Alleen `site/` wordt op GitHub Pages gepubliceerd; GRIB/NetCDF/NPZ
  blijven in de GitHub Actions-cache en komen niet op de website.
- De GitHub cache is niet onbeperkt; rolling caches kunnen worden verwijderd
  door het cachebeleid van GitHub. Bij een miss werkt de normale download.
  De statische cache wordt dagelijks vernieuwd; cache opslaan/herstellen
  kost ook tijd. Dit is geen gegarandeerde winst bij elke modelrun.
- PNG blijft het standaardformaat; alle kaarten en kaart-URL's eindigen op
  `.png`. De normale PNG-weergave is verliesvrij. Zoals in de werkende versie
  wordt bij >650 MB een PNG-paletcompressie toegepast (max. 256 kleuren), die
  geringe kleurverschillen kan geven. De resolutie en numerieke sneeuwvelden
  veranderen niet. Er is geen WebP-conversie in de standaardworkflow.
- Kaartreliëf: het reeds door Cartopy geprojecteerde achtergrondraster
  wordt binnen een proces hergebruikt (begrensd op 650 MB en 3 regio's;
  float32 in plaats van float64 voor het gecachte raster). Via
  `SNOW_PROJECTED_RELIEF: '0'` kan dit afzonderlijk uitgezet worden.
- Website toont de echte modelrun en het oorspronkelijke berekeningstijdstip
  van hergebruikte kaarten. Geen oude kaart als een model faalt; geen
  gedeeltelijke sneeuwtabellen van een mislukte modelrun.
- Sequentiële uitvoering behouden om gelijktijdige .part downloads en
  geheugendruk te vermijden. Eerst meten, daarna eventueel paralleliseren.

## Controle in de logs
- `GFS OK: 13 standalone forecast maps`
- `ECMWF OK: 80 standalone forecast maps`
- `ECMWF CACHE HIT: ...` of `GFS CACHE HIT: ...` als run en vensters gelijk zijn
- `DATA CACHE HIT: ...` / `In cache: ...`
- `MAP CACHE HIT: ...` voor ongewijzigde individuele kaarten
- `RELIEF PROJECTION CACHED: ...` per gebruikt kaartgebied
- `TIMING hybrid: ... min`, `TIMING ecmwf: ...`, `TIMING icon_d2: ...`,
  `TIMING gfs: ...`, `TIMING website: ...`
- `Publishing maps: ... MB; compact=False` (of True bij groottefallback)
- `Website: ok`

## Tests en beperkingen
Alle Python-bestanden compileren. De originele offline integratietests en
alpine_snow_tables.py self-test slagen, evenals de nieuwe tests voor exact
PNG-pixelbehoud, gewijzigde vensters, cache-bundels inclusief rasterdata,
GFS 13/ECMWF 20 kaarten per gebied, PNG-publicatie, ICON-D2-bestandsnamen
 en het geprojecteerde reliëf met een mock. De capturevoorbereiding is ook
tweemaal na elkaar getest. De PNG-workflow is syntactisch geparseerd.
Echte GRIB-downloads, Cartopy/ESRI-rendering, GitHub-cachetransfer en de
werkelijke rekentijd zijn hier niet live getest. Vergelijk koude en warme
runs voordat je een specifieke rekentijd verwacht. Bij problemen kan je
projectiecache uitschakelen met bovengenoemde variabele; zonder
`SNOW_CACHE_DIR` gebruikt de runner alleen de tijdelijke werkmap.
