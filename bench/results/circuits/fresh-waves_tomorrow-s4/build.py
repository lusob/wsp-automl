"""Hand-written forecast of tomorrow's max wave height H (metres), compared with 2.5 m.

Layer 0 holds physical quantities in raw units, layer 1 the signed distance of H from 2.5 m.
"""
import lib

net = lib.Net([9, 3], act="relu")


def ramp(u, terms, offset, text):
    """unit u = relu(sum(coef * raw feature) + offset), everything in raw units."""
    for name, coef in terms.items():
        net.W[0][u, lib.feat(name)] = lib.per_raw(name, coef)
        offset += coef * lib.raw(name, 0.0)
    net.b[0][u] = offset
    net.describe(0, u, text)


WAVE, WT, W0 = "wave_height_max_today_m", "wind_max_tomorrow_kmh", "wind_max_today_kmh"
P, LAT, GUST = "pressure_change_24h_hpa", "abs_latitude", "gusts_max_tomorrow_kmh"

ramp(0, {WAVE: 1}, 0, "today's max wave height (m): persistence")
ramp(1, {WT: 1}, 0, "tomorrow's max wind (km/h)")
ramp(2, {WT: 1}, -32, "tomorrow's wind above 32 km/h: wind sea starts to build")
ramp(3, {WT: 1}, -42, "tomorrow's wind above 42 km/h: near-gale, steeper growth")
ramp(4, {P: -1}, 0, "pressure fall (hPa): low approaching")
ramp(5, {P: 1}, 0, "pressure rise (hPa): storm has passed")
ramp(6, {W0: 1, WT: -1}, -5, "wind easing by more than 5 km/h: wind sea decays")
ramp(7, {LAT: 1}, 0, "absolute latitude: storm-track exposure")
ramp(8, {GUST: 1}, 0, "tomorrow's max gusts (km/h)")

# metres of wave height contributed per raw unit of each layer-0 quantity
METRES = [0.68, 0.02, 0.04, 0.04, 0.02, -0.03, -0.02, 0.009, 0.005]
# +0.5 mean reversion; the other terms are centred at wind 25, latitude 38, gusts 45
BASE = 0.5 - 0.02 * 25 - 0.009 * 38 - 0.005 * 45

THRESHOLD = 2.5
CAP = 3.6
for i, m in enumerate(METRES):
    net.W[1][0, i] = m
    net.W[1][1, i] = -m
    net.W[1][2, i] = m
net.b[1][0] = BASE - THRESHOLD
net.b[1][1] = THRESHOLD - BASE
net.b[1][2] = BASE - CAP
net.describe(1, 0, "metres by which forecast H exceeds 2.5 m")
net.describe(1, 1, "metres by which forecast H falls short of 2.5 m")
net.describe(1, 2, "forecast H beyond 3.6 m (flattens confidence)")

# About 0.45 m forecast error -> roughly 3.6 logits per metre, split over both classes
S = 1.8
net.W[2][1] = [S, -S, -0.8 * S]
net.W[2][0] = [-S, S, 0.8 * S]
net.save()
