"""build.py — hand-written ozone exceedance circuit: persistence + weather adjustments.

Every hidden unit is a relu ramp in RAW units (ug/m3, deg C, MJ/m2, km/h).
Read-out: score = log-odds of `high`; logits are (+score/2, -score/2).
"""
import numpy as np
import lib

net = lib.Net([11], act="relu")
score_w = np.zeros(11)


def ramp(u, terms, offset, weight, text):
    """unit u = relu(sum(slope * raw_feature) + offset); contributes `weight` per raw unit to the score."""
    b = offset
    for name, slope in terms.items():
        net.W[0][u, lib.feat(name)] = lib.per_raw(name, slope)
        b += slope * lib.raw(name, 0.0)
    net.b[0][u] = b
    score_w[u] = weight
    net.describe(0, u, text)


OZ, NO2 = "ozone_max_today", "no2_mean_today"
T0, T1 = "temp_max_today_c", "temp_max_tomorrow_c"
SUN, WIND = "solar_radiation_tomorrow_mj_m2", "wind_max_tomorrow_kmh"

# Persistence: neutral near 107, flattening far from the 100 ug/m3 limit.
ramp(0, {OZ: 1}, -107, 0.05, "ozone today above 107 (pushes high)")
ramp(1, {OZ: 1}, -180, -0.035, "ozone today above 180 (flattens the rise)")
ramp(2, {OZ: -1}, 107, -0.05, "ozone today below 107 (pushes ok)")
ramp(3, {OZ: -1}, 60, 0.03, "ozone today below 60 (flattens the fall)")
# Day-to-day temperature change: warming builds ozone, a cool-down flushes it.
ramp(4, {T1: 1, T0: -1}, 0, 0.15, "warming from today to tomorrow (pushes high)")
ramp(5, {T1: -1, T0: 1}, 0, -0.15, "cooling from today to tomorrow (pushes ok)")
# Photochemistry level.
ramp(6, {T1: -1}, 32, -0.05, "tomorrow cooler than 32 C (pushes ok)")
ramp(7, {SUN: 1}, 0, 0.04, "solar radiation tomorrow (pushes high)")
ramp(8, {SUN: -1}, 15, -0.15, "dim day, solar below 15 MJ/m2 (pushes ok)")
# Ventilation and precursors.
ramp(9, {WIND: 1}, 0, -0.04, "wind tomorrow (dilution, pushes ok)")
ramp(10, {NO2: 1}, 0, 0.015, "NO2 today (precursor, pushes high)")

# Centre the always-on ramps at a typical day: 24 C, 17 MJ/m2, 15 km/h, NO2 18.
bias = 0.05 * (32 - 24) - 0.04 * 17 + 0.04 * 15 - 0.015 * 18

net.W[1][0] = 0.5 * score_w
net.W[1][1] = -0.5 * score_w
net.b[1][:] = [0.5 * bias, -0.5 * bias]
net.save()
