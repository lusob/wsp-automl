"""build.py — hand-written persistence + dispersion circuit (see CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([6], act="relu")


def ramp(u, name, thr, desc):
    # relu(raw - thr): rises exactly 1 per raw unit (ug/m3 or km/h) above thr
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, 1.0))
    net.describe(0, u, desc)


ramp(0, "pm25_today", 2, "PM2.5 today above 2 (1 per ug/m3)")
ramp(1, "pm25_today", 30, "PM2.5 today above 30 (used to cap the PM2.5 ramp at 30)")
ramp(2, "no2_today", 2, "NO2 today above 2 (urban/traffic pollution signal)")
ramp(3, "no2_today", 60, "NO2 today above 60 (caps the NO2 ramp at 60)")
ramp(4, "wind_max_tomorrow_kmh", 5, "tomorrow max wind above 5 km/h (ventilation)")
ramp(5, "wind_max_tomorrow_kmh", 25, "tomorrow max wind above 25 km/h (caps the wind ramp)")

# risk score s = log-odds(high) in raw units:
#   0.25*(clip(pm25,2,30) - 14) + 0.04*(clip(no2,2,60) - 20) - 0.15*(clip(wind_tmrw,5,25) - 14)
w = np.array([0.25, -0.25, 0.04, -0.04, -0.15, 0.15])
bias = 0.25 * (2 - 14) + 0.04 * (2 - 20) - 0.15 * (5 - 14)

# logits: high = +T*s/2, ok = -T*s/2 (T < 1 tempers confidence: persistence fails on some days)
T = 0.7
net.W[1][0] = T * w / 2
net.W[1][1] = -T * w / 2
net.b[1][0] = T * bias / 2
net.b[1][1] = -T * bias / 2

net.save()
