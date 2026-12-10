# Ozone exceedance circuit (10 -> 11 relu -> 2), try 2

One additive score, the log-odds of `high`. Logits are (+score/2, -score/2); score > 0 predicts `high`.
Each hidden unit is a ramp in raw units, so each weight reads as "log-odds per unit".

- **Persistence (u0-u3)**: today's max ozone, neutral at 107 ug/m3, 0.05 per ug/m3 either side.
  The slope flattens to 0.015 above 180 and 0.02 below 60. This is the dominant signal.
- **Temperature change (u4, u5)**: tomorrow minus today, 0.15 per deg C; warming pushes `high`, cooling `ok`.
- **Temperature level (u6)**: -0.05 per deg C that tomorrow falls below 32 C; no extra effect above 32.
- **Sunlight (u7, u8)**: +0.04 per MJ/m2, plus a dim-day penalty of 0.15 per MJ/m2 below 15.
- **Ventilation (u9)**: -0.04 per km/h of wind.
- **Precursors (u10)**: +0.015 per ug/m3 of NO2.
- **Bias**: centres the weather terms on a typical day (24 C, 17 MJ/m2, 15 km/h, NO2 18).

Unused: latitude, month, cloud cover, humidity (to avoid memorising cities; sunlight and temperature cover much of it).

In-sample accuracy is 30/32 (try 1: 29/32). Slopes were set from domain knowledge and by reading the 32 rows.
The dim-day penalty was strengthened after seeing one try-1 miss, so the score is optimistic.
Remaining misses: two borderline tropical `high` days with ozone today of 92 and 109.
