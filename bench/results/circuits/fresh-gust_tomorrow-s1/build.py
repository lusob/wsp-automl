"""build.py — hand-written storm-persistence score.

Idea: tomorrow is windy if today is already gusty (weather systems persist ~1-2 days),
and the air is moist/stormy (high humidity) under low sea-level pressure (a depression nearby).
Score s = (gust-42)/5 + (humidity-65)/10 + (1015-pressure)/8 ; windy if s > ~1.2.
Each term is passed through layer 1 as a relu pair (positive part / negative part).
"""
import numpy as np
import lib

net = lib.Net([6], act="relu")

terms = [
    # (feature, centre, raw slope towards windy, description)
    ("gusts_max_today_kmh", 42.0, 1 / 5, "today's gusts above/below 42 km/h (persistence), 1 per 5 km/h"),
    ("humidity_mean_pct", 65.0, 1 / 10, "humidity above/below 65% (moist, stormy air), 1 per 10 pts"),
    ("pressure_msl_hpa", 1015.0, -1 / 8, "pressure below/above 1015 hPa (depression nearby), 1 per 8 hPa"),
]

u = 0
for name, c, slope, txt in terms:
    s = lib.per_raw(name, abs(slope))
    up = slope > 0
    # unit u: windy-side part; unit u+1: calm-side part
    lib.hinge(net, 0, u, name, c, scale=s, above=up)
    lib.hinge(net, 0, u + 1, name, c, scale=s, above=not up)
    net.describe(0, u, "+ " + txt + " [windy side]")
    net.describe(0, u + 1, "- " + txt + " [calm side]")
    u += 2

# read-out: windy logit = k * (sum(windy parts) - sum(calm parts) - 1.2), calm logit = 0
k = 0.8
for i in range(0, 6, 2):
    net.W[1][1, i] = k
    net.W[1][1, i + 1] = -k
net.b[1][1] = -k * 1.2
net.save()
