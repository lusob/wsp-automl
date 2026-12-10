"""build.py — hand-written river-rise circuit: persistence, crest detection, rain, tropical season."""
import numpy as np
import lib

net = lib.Net([12, 4], act="relu")
W0, b0 = net.W[0], net.b[0]


def ramp(u, coefs, lo, hi, text):
    """Units u, u+1: relu((s-lo)/(hi-lo)) and relu((s-hi)/(hi-lo)); their difference is a 0..1 ramp.
    s = sum(coef * raw feature)."""
    for k, thr in ((u, lo), (u + 1, hi)):
        const = 0.0
        for name, c in coefs.items():
            W0[k, lib.feat(name)] = lib.per_raw(name, c) / (hi - lo)
            const += c * lib.raw(name, 0.0)
        b0[k] = (const - thr) / (hi - lo)
        net.describe(0, k, f"{text}: {'start' if k == u else 'saturation'} at {thr}")
    return u


C1, C3, Q = "discharge_change_1d_pct", "discharge_change_3d_pct", "discharge_today_m3s"

# --- layer 1: six saturating 0..1 detectors (two relu units each) ---
MOM = ramp(0, {C1: 1.0}, 0.0, 2.0, "rising today (1d change %)")
DEC = ramp(2, {C3: 1.0, C1: -3.5}, 3.0, 10.0, "rise slowing down (3d change - 3.5 * 1d change)")
RAIN = ramp(4, {"precip_last3d_mm": 1.0, "precip_today_mm": 1.0, "precip_tomorrow_mm": 1.0}, 8.0, 25.0,
            "rain index (last 3d + today + tomorrow, mm)")
NOTSMALL = ramp(6, {Q: 1.0}, 20.0, 100.0, "not a tiny stream (m3/s)")
BIG = ramp(8, {Q: 1.0}, 1000.0, 3000.0, "big river (m3/s)")
# tropical minus late season: low latitude, with each month after August costing 1
W0[10, lib.feat("abs_latitude")] = lib.per_raw("abs_latitude", -0.2)
b0[10] = 0.2 * (25.0 - lib.raw("abs_latitude", 0.0))
net.describe(0, 10, "tropical: latitude below 25 (1 at 20)")
lib.hinge(net, 0, 11, "month", 8.0, scale=lib.per_raw("month", 1.0))
net.describe(0, 11, "months after August")


# --- layer 2: gated rules ---
def add(unit, u, w):
    """Add w * ramp(u) to a layer-2 unit."""
    net.W[1][unit, u] += w
    net.W[1][unit, u + 1] -= w


add(0, MOM, 1.0)
add(0, DEC, -1.0)
add(0, NOTSMALL, 0.5)
net.b[1][0] = -0.5
net.describe(1, 0, "persistent rise: rising AND NOT slowing; halved on tiny flashy streams")

add(1, RAIN, 1.0)
add(1, BIG, -0.5)
net.describe(1, 1, "effective rain: local rain, discounted on big rivers")

# tropical is 1 at lat 20 and 2.7 at 11.6; subtracting a large multiple of month closes the gate after August
net.W[1][2, 10] = 0.5
net.W[1][2, 11] = -3.0
net.describe(1, 2, "tropical AND July/August: monsoon limb still rising")

net.W[1][3, 10] = 0.5
net.W[1][3, 11] = 0.0
add(3, RAIN, -2.0)
net.describe(1, 3, "tropical AND dry locally: no local support for a rise")

# --- read-out: log-odds of rising, split symmetrically over the two logits ---
score = np.array([2.6, 3.0, 1.6, -0.8])
bias = -2.0
net.W[2][1], net.b[2][1] = score / 2, bias / 2
net.W[2][0], net.b[2][0] = -score / 2, -bias / 2

net.save()
