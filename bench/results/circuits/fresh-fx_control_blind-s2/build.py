"""build.py — small hand-set additive score (see CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([10], act="relu")

# Evidence for c1, in log-odds per std of the feature.
SLOPE = {"f1": 0.9, "f3": -0.25}
# Saturating ramps: (feature, start, end, log-odds of c1 once past the end, meaning)
RAMPS = [
    ("f3", 46.6, 47.4, -0.9, "f3 high (above ~47): evidence for c0"),
    ("f4", -42.8, -43.4, 1.8, "f4 very low (below ~-43): evidence for c1"),
    ("f4", -40.6, -40.0, 0.8, "f4 above the middle band (over ~-40.3): mild evidence for c1"),
]
PRIOR = -0.2     # log-odds of c1 for an average row in the middle f4 band


def readout(unit, log_odds):
    """Split evidence symmetrically over the two logits."""
    net.W[1][0, unit] = -log_odds / 2
    net.W[1][1, unit] = log_odds / 2


u = 0
for name, slope in SLOPE.items():
    mean = lib.raw(name, 0.0)
    lib.hinge(net, 0, u, name, mean, above=True)
    readout(u, slope)
    net.describe(0, u, f"{name} above its mean ({slope:+.2f} log-odds of c1 per std)")
    lib.hinge(net, 0, u + 1, name, mean, above=False)
    readout(u + 1, -slope)
    net.describe(0, u + 1, f"{name} below its mean ({-slope:+.2f} log-odds of c1 per std)")
    u += 2

for name, start, end, log_odds, text in RAMPS:
    # relu(start ramp) - relu(end ramp) goes 0 -> 1 between start and end, then stays at 1
    scale = 1.0 / abs(lib.z(name, end) - lib.z(name, start))
    above = end > start
    lib.hinge(net, 0, u, name, start, scale=scale, above=above)
    lib.hinge(net, 0, u + 1, name, end, scale=scale, above=above)
    readout(u, log_odds)
    readout(u + 1, -log_odds)
    net.describe(0, u, text)
    net.describe(0, u + 1, f"caps the previous unit at 1 (past {name}={end})")
    u += 2

net.b[1][:] = [-PRIOR / 2, PRIOR / 2]
net.save()
