# Post-cutoff data

Rows dated 1 July – 30 November 2026, built by `bench/fresh.py` and `bench/fresh_more.py` from public sources
(`raw_*.csv` are the downloads, the other files the tasks). The data are redistributed under the terms of each source;
cite them as below if you reuse them.

| Files | Source | Terms |
|---|---|---|
| `raw_weather*.csv`, `raw_air.csv`, `raw_ozone.csv`, `raw_marine.csv`, `raw_rivers.csv` and the tasks built from them | [Open-Meteo](https://open-meteo.com/) APIs (weather, air quality, marine, flood). They draw on ERA5 / Copernicus, CAMS and GloFAS data | CC BY 4.0 (Open-Meteo); Copernicus data: attribution required |
| `raw_quakes.csv`, `quake_felt.csv` | [USGS Earthquake Catalog](https://earthquake.usgs.gov/fdsnws/event/1/), including "Did You Feel It?" reports | Public domain (U.S. Government work) |
| `raw_hn.csv`, `hn_popular.csv` | [Hacker News Search API](https://hn.algolia.com/api) (Algolia). `raw_hn.csv` keeps the public story titles, URLs, points and tags (which include the poster's public username); the task uses only derived title features | Public Hacker News content, kept for reproducibility; remove on request |
| `raw_fx.csv`, `fx_control.csv` | [Frankfurter](https://frankfurter.dev/) (European Central Bank reference rates) | ECB reference rates are free to reuse with attribution |

The references for each source are in `paper/refs.bib`.
