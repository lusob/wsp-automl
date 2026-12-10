"""build.py — hand-written ozone exceedance circuit: persistence + weather adjustment.

Score s = log-odds of "high" (tomorrow's max ozone > 100 ug/m3); logits = (+s/2, -s/2).
Each relu unit is in raw units (ug/m3, deg C, MJ, km/h ...), the read-out holds the log-odds per raw unit.
"""
import lib

net = lib.Net([10], act="relu")
score_bias = 0.0
u = 0


def unit(slopes, offset, weight, text, centre=0.0):
    """relu(sum(slope * raw) + offset), read out with `weight` log-odds per raw unit.

    `centre` is the unit's value on a neutral, borderline day (contributes zero there)."""
    global u, score_bias
    b = offset
    for name, s in slopes.items():
        net.W[0][u, lib.feat(name)] = lib.per_raw(name, s)
        b += s * lib.z(name, 0.0) * -lib.per_raw(name, 1.0)  # s * mean
    net.b[0][u] = b
    net.W[1][0, u] = weight / 2
    net.W[1][1, u] = -weight / 2
    score_bias -= weight * centre
    net.describe(0, u, text)
    u += 1


O3, NO2 = "ozone_max_today", "no2_mean_today"
T0, T1 = "temp_max_today_c", "temp_max_tomorrow_c"
SUN, CLOUD = "solar_radiation_tomorrow_mj_m2", "cloud_cover_tomorrow_pct"
WIND, HUM = "wind_max_tomorrow_kmh", "humidity_tomorrow_pct"

# Persistence: neutral at 100 ug/m3 today, steep up to 150, then nearly flat
unit({O3: 1}, -40, 0.075, "ozone today above 40 (persistence, main driver)", centre=60)
unit({O3: 1}, -150, -0.060, "ozone today above 150: flattens the persistence ramp")
# Photochemistry: warmth and sunshine tomorrow
unit({T1: 1}, -10, 0.10, "tomorrow's max temp above 10C (warm -> more ozone)", centre=15)
unit({SUN: 1}, -4, 0.15, "tomorrow's solar radiation above 4 MJ (photolysis)", centre=12)
# Change of air mass relative to today
unit({T1: 1, T0: -1}, 0, 0.15, "warming from today to tomorrow")
unit({T1: -1, T0: 1}, 0, -0.15, "cooling from today to tomorrow (front, cleaner air)")
# Dispersion, cloud, humidity, titration
unit({WIND: 1}, -10, -0.12, "tomorrow's max wind above 10 km/h (dispersion)", centre=3)
unit({CLOUD: 1}, 0, -0.0075, "cloud cover tomorrow", centre=50)
unit({HUM: 1}, -40, -0.015, "humidity tomorrow above 40% (moist air destroys ozone)", centre=30)
unit({NO2: 1}, -30, -0.015, "NO2 today above 30 (fresh NOx titrates ozone)")

score_bias += -0.3  # slight prior towards "ok" (59% of rows, regression to the mean)
net.b[1][0] = score_bias / 2
net.b[1][1] = -score_bias / 2
net.save()
