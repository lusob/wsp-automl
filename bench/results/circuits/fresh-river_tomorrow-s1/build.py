"""build.py — hand-written river-rise circuit: momentum + rain - flash recession."""
import numpy as np
import lib

net = lib.Net([12, 5], act="relu")

# Layer 1: each ramp is a pair of hinges; (first - second) goes 0 -> 1 between lo and hi, then stays flat.
RAMPS = [
    ("discharge_change_1d_pct", -2, 2, "1-day trend is upward"),
    ("discharge_change_3d_pct", -5, 5, "3-day trend is upward"),
    ("precip_tomorrow_mm", 1, 8, "meaningful rain tomorrow"),
    ("precip_today_mm", 4, 12, "heavy rain today"),
    ("discharge_today_m3s", 100, 20, "small river (low discharge)"),
    ("discharge_change_1d_pct", 5, 10, "sharp 1-day spike"),
]
for k, (name, lo, hi, text) in enumerate(RAMPS):
    scale = 1.0 / abs(lib.z(name, hi) - lib.z(name, lo))
    above = hi > lo
    lib.hinge(net, 0, 2 * k, name, lo, scale=scale, above=above)
    lib.hinge(net, 0, 2 * k + 1, name, hi, scale=scale, above=above)
    net.describe(0, 2 * k, f"{text}: ramp starting at {name}={lo}")
    net.describe(0, 2 * k + 1, f"{text}: cap, cancels the ramp past {name}={hi}")


def add_ramp(unit, k, w):
    """Add w * (saturated ramp k) to the input of second-layer unit."""
    net.W[1][unit, 2 * k] += w
    net.W[1][unit, 2 * k + 1] -= w


# Layer 2: units 0-3 = the saturated ramps in [0, 1]
for k in range(4):
    add_ramp(k, k, 1.0)
    net.describe(1, k, f"{RAMPS[k][3]} (0..1)")

# unit 4 = small river AND sharp spike AND NOT rain tomorrow
add_ramp(4, 4, 1.0)
add_ramp(4, 5, 1.0)
add_ramp(4, 2, -1.0)
net.b[1][4] = -1.0
net.describe(1, 4, "flash recession: small river just spiked and no rain is coming")

# Read-out: evidence for rising, split symmetrically over the two logits
WEIGHTS = {0: 1.8, 1: 1.7, 2: 1.5, 3: 1.5, 4: -1.5}
BIAS = -3.0
for u, w in WEIGHTS.items():
    net.W[2][1, u] = w / 2
    net.W[2][0, u] = -w / 2
net.b[2][1] = BIAS / 2
net.b[2][0] = -BIAS / 2

net.save()
