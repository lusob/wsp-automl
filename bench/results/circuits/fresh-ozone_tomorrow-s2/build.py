"""build.py — hand-written ozone-exceedance circuit.

Risk score S (in "evidence units", >0 means high ozone tomorrow):
  S = (ozone_today - 110)/40          persistence of the polluted air mass
    + (temp_tomorrow - 25)/6          heat drives photochemistry
    + (solar_tomorrow - 18)/8         sunlight drives photochemistry
    - (cloud_tomorrow - 60)/40        cloud blocks UV
    - relu(wind_tomorrow - 22)/3      only strong wind ventilates / dilutes
logit_high - logit_ok = K * S
"""
import numpy as np
import lib

K = 1.2  # evidence -> logit scale

# (feature, centre, raw slope of S)
TERMS = [
    ("ozone_max_today", 110.0, 1 / 40),
    ("temp_max_tomorrow_c", 25.0, 1 / 6),
    ("solar_radiation_tomorrow_mj_m2", 18.0, 1 / 8),
    ("cloud_cover_tomorrow_pct", 60.0, -1 / 40),
]

net = lib.Net([2 * len(TERMS) + 1], act="relu")
HIGH, OK = 0, 1

u = 0
for name, centre, slope in TERMS:
    s = lib.per_raw(name, abs(slope))
    sign = 1.0 if slope > 0 else -1.0
    lib.hinge(net, 0, u, name, centre, scale=s, above=True)
    lib.hinge(net, 0, u + 1, name, centre, scale=s, above=False)
    net.describe(0, u, f"{name} above {centre} (|S slope| {abs(slope):.3f}/unit)")
    net.describe(0, u + 1, f"{name} below {centre} (|S slope| {abs(slope):.3f}/unit)")
    # pos part minus neg part = |slope|*(x-centre); sign gives direction in S
    net.W[1][HIGH, u] = K * sign
    net.W[1][HIGH, u + 1] = -K * sign
    u += 2

# strong-wind ventilation hinge
lib.hinge(net, 0, u, "wind_max_tomorrow_kmh", 22.0, scale=lib.per_raw("wind_max_tomorrow_kmh", 1 / 3), above=True)
net.describe(0, u, "wind tomorrow above 22 km/h (ventilation, 1 per 3 km/h)")
net.W[1][HIGH, u] = -K

net.b[1][HIGH] = 0.0
net.b[1][OK] = 0.0
net.save()
