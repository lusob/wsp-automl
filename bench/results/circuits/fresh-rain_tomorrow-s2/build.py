"""build.py — hand-written rain-tomorrow circuit (see CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([6, 6], act="sigmoid")
W0, b0, W1, b1, W2, b2 = net.W[0], net.b[0], net.W[1], net.b[1], net.W[2], net.b[2]


def step(u, name, thr, k_raw, above=True):
    """Layer-1 soft step: sigmoid(k_raw * (x - thr)) in raw units (flipped if not above)."""
    s = lib.per_raw(name, k_raw) * (1 if above else -1)
    W0[u, lib.feat(name)] = s
    b0[u] = -s * lib.z(name, thr)


# ---- layer 1: detectors ----
step(0, "precip_hours_today", 4.5, 3.0)
net.describe(0, 0, "A: it rained >= ~5 hours today (persistent rain system)")
step(1, "humidity_mean_pct", 70, 0.5)
net.describe(0, 1, "B: humid air, mean RH above ~70%")
step(2, "pressure_msl_hpa", 1017, 1.5, above=False)
net.describe(0, 2, "C: low/normal pressure, MSLP below ~1017 hPa (no anticyclone)")
step(3, "pressure_change_24h_hpa", 5, 1.5)
net.describe(0, 3, "D: pressure jumped > 5 hPa in 24h (front passed, clearing)")
step(4, "abs_latitude", 15, 1.0, above=False)
net.describe(0, 4, "E: tropics, |lat| below ~15 deg")
step(5, "month", 9, 0.5)
net.describe(0, 5, "M: season ramp, ~linear in month (later in Jul-Nov -> higher)")

# ---- layer 2: logic ----
W1[0, 0], W1[0, 1], b1[0] = 10, 10, -15          # A AND B
net.describe(1, 0, "A AND B: rained for hours today in humid air")
for u in (1, 2, 3, 4):                            # sharpen-and-pass B, C, D, E
    W1[u, u], b1[u] = 10, -5
net.describe(1, 1, "pass B (humid)")
net.describe(1, 2, "pass C (low pressure)")
net.describe(1, 3, "pass D (pressure jump -> clearing)")
net.describe(1, 4, "pass E (tropics)")
W1[5, 5], b1[5] = 4, -2                           # gentle pass of month ramp (~linear)
net.describe(1, 5, "pass M (season ramp, ~0.11 per month around 0.5)")

# ---- read-out: rain logit minus dry logit = k * (score - 2.75) ----
k = 1.2
score_w = np.array([2.0, 1.0, 1.0, -4.0, 0.5, 4.5])
W2[1, :] = k * score_w
b2[1] = k * (-2.75 - 4.5 * 0.5)                   # threshold, and centre the month ramp at 0.5
# dry logit stays 0

net.save()
