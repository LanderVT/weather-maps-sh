# Sneeuwhoogte.nl – modelupdate (december 2026)

Deze bundel bevat de volledige Python-set op basis van de aangeleverde versies, met de oorspronkelijke bestandsnamen (zonder `(1)`, `(3)` enz.). De vier actieve kaartmodellen zijn **Hybrid, ECMWF, ICON-D2 en GFS**. De vijfde tab bevat de bestaande regionale sneeuwtabellen, nu inclusief GFS. ICON-CH2 blijft als rekenbibliotheek aanwezig, maar wordt net als in de bestaande productieconfiguratie niet als zelfstandig model of Hybrid-invoer gedraaid.

## 1. Installatie op GitHub

1. Maak een commit/backup van de huidige repository `weather-maps-sh`.
2. Pak de ZIP uit. Kopieer de `.py`-bestanden naar de **root** van de bestaande repository en overschrijf de bestanden met dezelfde naam. Laat `logo-sneeuwhoogte.png` en andere bestaande bestanden staan. `generate.py` is niet nodig voor de nieuwe workflow en is bewust niet aangepast.
3. Gebruik de bestaande workflow, maar zet daarin `ECMWF_AREAS: alps,full,alps_west,alps_east`. Voeg onderstaande GFS-variabelen toe. Als je de hele workflow wil vervangen, kopieer dan de inhoud van `workflow_example.yml` naar het bestaande `.github/workflows/<naam>.yml`. Maak niet tegelijkertijd een tweede actieve workflow. De voorbeeldworkflow gebruikt een uurlijkse cron op minuut 17; behoud gerust je huidige cron en andere repository-specifieke instellingen.
4. De workflow moet, zoals voorheen, achtereenvolgens `python enable_alpine_capture.py`, `python run_forecast.py` en `python alpine_snow_tables.py build` uitvoeren. Zorg dat de snapshotcache vóór de nieuwe run leeg is. De nieuwe `enable_alpine_capture.py` moet samen met de nieuwe runner worden geïnstalleerd: de oude versie verwachtte de oude drie modeltabs en werkt hier niet meer.
5. Commit alle bestanden samen. Start één handmatige GitHub Actions-run via **Run workflow**. Controleer de logs en `site/status.json` op alle vier modellen. De workflow publiceert ook bij een individuele modelfout; `succeeded` op GitHub alleen bewijst dus niet dat elke modeltab werkt.

## 2. Workflow-instellingen

```yaml
ECMWF_AREAS: alps,full,alps_west,alps_east
ECMWF_N_DAYS: '7'
ECMWF_DPI: '200'
ECMWF_EXTRA_DPI: '150'
ECMWF_GRID_STEP_ALPS: '0.008'
ECMWF_GRID_STEP_FULL: '0.012'
GFS_AREAS: alps
GFS_N_DAYS: '7'
GFS_DPI: '150'
GFS_EXTRA_DPI: '150'
GFS_GRID_STEP_ALPS: '0.008'
GFS_GRID_STEP_FULL: '0.012'
GFS_MAX_RUN_AGE_H: '24'
GFS_DOWNLOAD_SOURCE: auto
```

De bestaande `HYBRID_*`- en `ICON_D2_*`-instellingen kunnen behouden blijven. `GFS_AREAS: alps,full,alps_west,alps_east` activeert ook de drie aanvullende GFS-kaartgebieden; standaard wordt alleen de volledige Alpenboog voor GFS gemaakt om runtime en websitegrootte te beperken. De bestaande `ECMWF_AREAS: alps` uit een oude workflow moet expliciet vervangen worden, anders komen de extra kaartgebieden niet tevoorschijn.

## 3. Wat is veranderd?

### ICON-D2

De DWD Open Data-migratie van 30 november 2026 verwijderde de oude `.../icon-d2/grib/`-structuur en de regular-lat-lon `.grib2.bz2`-bestanden. De nieuwe v1-directory bevat losse, ongecomprimeerde GRIB2-bestanden op het native driehoeksrooster. De URL wordt nu opgebouwd als:

```text
https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/SNOW_GSP/r/YYYY-MM-DDTHH%3A00/s/PT048H00M.grib2
```

Voor drukvlakken bijvoorbeeld `.../p/T/lvt1/100/lv1/85000/r/.../s/PT006H00M.grib2`. De nieuwe gedeelde module `dwd_icon_native.py` haalt CLAT, CLON en HSURF op voor de gekozen run en herroostert de velden naar een regelmatig 0.02° lon/lat-rooster met nearest-neighbour (lokaal metrische afstand, masker aan de buitenrand; geen verre extrapolatie). De nearest-neighbour-stap is bewust gekozen om onder meer ontbrekende SNOWLMT-cellen niet uit te smeren. Het bestaande interpolatie- en downscalingproces erna blijft behouden. De oorspronkelijke sneeuw-/vorstgrenskaarten, dagvensters, sneeuwvalberekening, temperatuurkaarten en regionale tabelcapture blijven bestaan. Ook `SnowDays_ICON-D2.py` binnen Hybrid is omgezet; alleen de standalone wrapper aanpassen zou onvoldoende zijn. De nieuwe remapping is niet identiek aan DWD's voormalige officiële regular-lat-lon-interpolatie; controleer de ruimtelijke patronen van de eerste echte run.

### GFS

GFS 0.25° gebruikt dezelfde meteorologische methode als ECMWF: 925/850/700 hPa temperatuur, relatieve vochtigheid en geopotentiële hoogte, neerslag, nattebol-sneeuwgrens, bestaande hoogtecorrectie, variabele sneeuwdichtheid en mini-sneeuwdekmodel. De downloads gebruiken de NOAA AWS-mirror met HTTP byte ranges en zo nodig NOMADS GRIB-filter. Er worden uitsluitend de vereiste velden opgehaald en er wordt zesuurlijks gerekend. De APCP-accumulatieperiode wordt gecontroleerd: een direct 6-uursveld wordt niet opnieuw gedifferentieerd; een accumulatie vanaf de run wordt alleen gedifferentieerd wanneer beide eindpunten beschikbaar zijn. GFS is een extra **afzonderlijk** model, geen nieuw Hybrid-lid; de bestaande Hybrid-gewichten zijn ongewijzigd.

### Kaartgebieden en kaartstijl

| Sleutel | Domein (W, E, S, N) | Standaard ECMWF | Standaard GFS |
| --- | --- | --- | --- |
| alps | 5.0, 16.8, 43.6, 49.0 | ja | ja |
| full | 2.4, 9.6, 47.3, 53.8 | ja | nee |
| alps_west | 5.0, 11.0, 43.6, 48.0 | ja | nee |
| alps_east | 9.0, 16.8, 44.8, 49.0 | ja | nee |

West- en Oost-Alpen zijn uitsneden van dezelfde **numerieke** Alpenvelden; er wordt geen bestaande PNG uitvergroot en er zijn geen extra meteorologische berekeningen voor de zooms. De overlap is bewust gekozen. `full` gebruikt het al in je ECMWF-code voorziene Benelux/Vogezen/Sauerland-domein met een eigen DEM. Voor dat lage domein wordt de ondergrens van de berekende sneeuwvalgrens verlaagd van 0 naar -2000 m: anders zou bij echt koude lucht op zeeniveau maximaal de helft van de neerslag als sneeuw worden gerekend. De oorspronkelijke Alpenberekeningen blijven op hun bestaande sneeuwgrensbegrenzing. Een 0.25°-model kan inversies en neerslagfase in laagland niet fijn oplossen, ook na downscaling.

Op de regionale kaarten krijgen skigebieden prioriteit en een warmgele driehoek met naam, onder andere Chamonix, Val Thorens, Tignes, Zermatt, Verbier, Grindelwald, Davos, St. Moritz, St. Anton, Ischgl, Sölden, Mayrhofen, Saalbach, Kaprun, Cortina, Val Gardena, Winterberg en La Bresse. De bestaande botsingscontrole kan dicht bij elkaar liggende labels weglaten. De resortlijst en domeingrenzen zijn centraal te wijzigen in `weather_regions.py`. Bij zeven dagen worden per gebied 7 dagkaarten, 6 cumulatieve kaarten en 7 kaarten met nieuwe sneeuw op de grond gemaakt, dus 80 ECMWF-kaarten en standaard 20 GFS-kaarten. Het aantal Hybrid- en ICON-D2-kaarten hangt af van de lokale dagvensters en de optionele temperatuurkaarten.

De bestaande slate-kaartstijl, logo, kleuren, kaartgroepen en PNG-bestandsnamen blijven behouden. De hoofd-Alpenkaart van ECMWF blijft op 200 DPI; nieuwe ECMWF-regiokaarten en GFS standaard op 150 DPI. De regio's zijn selecteerbaar per model op de website. Als de PNG's samen meer dan 650 MB beslaan, worden de gepubliceerde kopieën met een 256-kleurenpalet gecomprimeerd om het Pages-artifact te beperken (dit kan subtiele visuele kleurverschillen geven, maar verandert de numerieke velden niet). De bestandsnamen en PNG-indeling blijven hetzelfde. Als de website zelfs dan boven 750 MB uitkomt, verwijdert de runner de grootste volledige modelpanelen tot het onder de limiet ligt, met een foutstatus in plaats van alle kaarten te wissen; verlaag in dat geval de DPI of het aantal regio's. De eerste run kan aanzienlijk langer duren dan de oude 14 minuten wegens het grotere aantal kaarten en extra downloads.

### Webcams en sneeuwtabellen

Alle webcamlinks, hotspots, georeferentie-sidecars, schakelaars, CSS, JS en camera-logica zijn uit de productiecode verwijderd. De 16 bestaande Alpine regio's, 5 hoogtes en P25–P75-methodiek blijven behouden. GFS is een extra keuze in de sneeuwtabellen. Tabellen worden alleen uit de echte numerieke sneeuwvelden opgebouwd, niet uit de kaartkleuren; de extra zooms tellen niet dubbel mee.

## 4. Validatie

Uitgevoerd in de beschikbare offline omgeving:
- Syntaxcompilatie van alle productie- en testbestanden.
- Bestaande `alpine_snow_tables.py self-test`: geslaagd.
- `enable_alpine_capture.py` tweemaal uitgevoerd op een kopie van de scripts; beide uitvoeringen en compilatie geslaagd.
- `test_weather_update.py`: geslaagd met synthetische velden, controle van DWD-URL's en native raster/masker, GFS-index en APCP-intervallen, gelijkheid van de neerslagfysica met gelijke invoer, uitsneden en DEM-alignment, website/model-tabs en GFS-tabelcapture.

Niet uitgevoerd: volledige live modelrun, echte GRIB-decodering en kaartweergave met Cartopy/ESRI. Deze uitvoeringsomgeving heeft geen netwerktoegang voor de Python-downloads en geen ecCodes/Cartopy/cfgrib. De nieuwe DWD-directory's en file naming zijn wel gecontroleerd in de openbare directory-indexen. De GFS-bronstructuur is gecontroleerd tegen NOAA/NOMADS en AWS Open Data. De voorbeeldworkflow installeert de echte bibliotheken en voert de lokale tests uit; controleer daarna de eerste echte operationele run. Deze update is dus niet reeds op GitHub gedeployed of met live kaarten gegarandeerd.

## 5. Bronlinks

- DWD v1 parameterlijst: https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/
- DWD native-grid-documentatie: https://gitlab.opencode.de/dwd/open-data/regrid-native-icon-grid
- NOAA GFS 0.25°: https://nomads.ncep.noaa.gov/gribfilter.php?ds=gfs_0p25
- NOAA Open Data AWS: https://registry.opendata.aws/noaa-gfs-bdp-pds/
