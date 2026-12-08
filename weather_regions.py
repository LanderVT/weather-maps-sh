"""Shared names and map extents (west, east, south, north), lon/lat."""
REGION_NAMES = {
    'alps':'Alpen', 'full':'Benelux / Vogezen / Sauerland / Zwarte Woud',
    'alps_west':'Westelijke Alpen', 'alps_east':'Oostelijke Alpen',
}
REGION_EXTENTS = {
    'alps':(5.0,16.8,43.6,49.0), 'full':(2.4,9.6,47.3,53.8),
    'alps_west':(5.0,11.0,43.6,48.0), 'alps_east':(9.0,16.8,44.8,49.0),
}
# Geographic village/valley locations, not the centroid of a ski area.
RESORTS = {
    'full': [('Botrange',6.09255,50.50158),('Winterberg',8.53,51.20),('Willingen',8.61,51.30),
             ('Baraque de Fraiture',5.73,50.25),
             ('La Bresse',6.88,48.00),('Gérardmer',6.88,48.07),('Feldberg',8.00,47.86)],
    'alps_west': [('Chamonix',6.87,45.92),('Val Thorens',6.58,45.30),
                  ('Tignes',6.91,45.47),('Alpe d’Huez',6.07,45.09),
                  ('Les Deux Alpes',6.12,45.01),('Serre Chevalier',6.56,44.94),
                  ('Les Arcs',6.78,45.57),('Avoriaz',6.78,46.19),
                  ('Verbier',7.23,46.10),('Zermatt',7.75,46.02),
                  ('Saas-Fee',7.93,46.11),('Grindelwald',8.04,46.62),
                  ('Engelberg',8.40,46.82),('Andermatt',8.59,46.64),
                  ('Davos',9.83,46.80),('St. Moritz',9.84,46.50),
                  ('Cervinia',7.63,45.94),('Courmayeur',6.97,45.79),
                  ('Sestriere',6.88,44.96),('Isola 2000',7.16,44.19),
                  ('Livigno',10.14,46.54),('St. Anton',10.27,47.13)],
    'alps_east': [('St. Anton',10.27,47.13),('Lech',10.14,47.21),
                  ('Ischgl',10.29,47.01),('Sölden',11.01,46.97),
                  ('Obergurgl',11.03,46.87),('Mayrhofen',11.87,47.17),
                  ('Gerlos',12.04,47.22),('Kitzbühel',12.39,47.45),
                  ('Saalbach',12.64,47.39),('Kaprun',12.76,47.27),
                  ('Obertauern',13.56,47.25),('Schladming',13.69,47.39),
                  ('Bad Gastein',13.13,47.12),('Nassfeld',13.27,46.56),
                  ('Cortina',12.14,46.54),('Val Gardena',11.73,46.56),
                  ('Alta Badia',11.87,46.55),('Kronplatz',11.94,46.74),
                  ('Madonna di Campiglio',10.83,46.23),('Livigno',10.14,46.54),
                  ('Davos',9.83,46.80),('St. Moritz',9.84,46.50),
                  ('Kranjska Gora',13.78,46.48),('Vogel',13.84,46.27)],
}
