"""build.py — hand-written network: two c0 rules, each with two vetoes."""
import numpy as np
import lib

net = lib.Net([10, 3], act="relu")

# Layer 1: each detector is a pair of hinges; (start unit - end unit) is a ramp 0 -> 1 that then stays at 1.
# name: (feature, value where ramp is 0, value where ramp reaches 1)
RAMPS = {
    "f5_low": ("f5", -29.10, -29.30),
    "f9_high": ("f9", 9.20, 9.60),
    "f3_high": ("f3", -28.04, -25.57),
    "f1_low": ("f1", 44.13, 44.07),
    "f4_high": ("f4", 20.05, 20.30),
}
unit = {}
for i, (name, (col, start, end)) in enumerate(RAMPS.items()):
    above = end > start
    scale = 1.0 / abs(lib.z(col, end) - lib.z(col, start))
    lib.hinge(net, 0, 2 * i, col, start, scale=scale, above=above)
    lib.hinge(net, 0, 2 * i + 1, col, end, scale=scale, above=above)
    net.describe(0, 2 * i, f"{name}: ramp starts at {col}={start}")
    net.describe(0, 2 * i + 1, f"{name}: saturation, subtracted past {col}={end}")
    unit[name] = 2 * i


def use(target, name, w):
    """Feed w * (saturated detector) into second-layer unit `target`."""
    net.W[1][target, unit[name]] = w
    net.W[1][target, unit[name] + 1] = -w


# Layer 2, unit 0: f5 low AND f9 high, vetoed by f1 low or f4 high
use(0, "f5_low", 1.0)
use(0, "f9_high", 1.0)
use(0, "f1_low", -1.0)
use(0, "f4_high", -1.0)
net.b[1][0] = -1.0
net.describe(1, 0, "f5 low AND f9 high, unless f1 low or f4 high -> c0")

# Layer 2, unit 1: f3 high, with the same vetoes
use(1, "f3_high", 1.0)
use(1, "f1_low", -1.0)
use(1, "f4_high", -1.0)
net.describe(1, 1, "f3 high, unless f1 low or f4 high -> c0")

# Layer 2, unit 2: both rules at once, used to stop their evidence from simply adding up (soft OR)
use(2, "f5_low", 1.0)
use(2, "f9_high", 1.0)
use(2, "f3_high", 1.0)
use(2, "f1_low", -1.0)
use(2, "f4_high", -1.0)
net.b[1][2] = -2.0
net.describe(1, 2, "both c0 rules fire together -> cancels most of the double counting")

# Read-out: logit(c0) - logit(c1) = -2.2 + 3.4 * rule0 + 2.8 * rule1 - 2.4 * both
net.W[2][0] = [1.7, 1.4, -1.2]
net.W[2][1] = [-1.7, -1.4, 1.2]
net.b[2][:] = [-1.1, 1.1]

net.save()
