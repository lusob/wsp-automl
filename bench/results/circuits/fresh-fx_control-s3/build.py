"""build.py — hand-written FX direction circuit: four clipped ramps and a small additive read-out."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
DOWN, UP = 0, 1


def ramp(u, col, start, full, weight, text):
    """Units u, u+1: relu(t) - relu(t - 1), i.e. 0 at `start`, 1 at `full` and beyond.
    `weight` is the change in the up-minus-down logit when the ramp is full."""
    above = full > start
    scale = 1.0 / abs(lib.z(col, full) - lib.z(col, start))
    lib.hinge(net, 0, u, col, start, scale=scale, above=above)
    lib.hinge(net, 0, u + 1, col, full, scale=scale, above=above)
    for unit, sign in ((u, 1.0), (u + 1, -1.0)):
        net.W[1][UP, unit] = sign * weight / 2
        net.W[1][DOWN, unit] = -sign * weight / 2
    net.describe(0, u, f"{text}: ramp starting at {col}={start}")
    net.describe(0, u + 1, f"{text}: clips the ramp at {col}={full}")


ramp(0, "ret_1d_pct", -0.10, -0.20, 1.2, "one-day reversal, euro fell today -> up")
ramp(2, "weekday_mon0", 2, 3, 1.2, "late week (Thu/Fri) -> up")
ramp(4, "ret_20d_pct", 0.2, 0.7, 1.0, "20-day uptrend -> up")
ramp(6, "ret_5d_pct", 0.6, 1.6, -2.2, "overextended 5-day spike -> down")

# With no signal active, lean down (quiet Mon-Wed rows are mostly down).
BIAS = -0.7
net.b[1][UP] = BIAS / 2
net.b[1][DOWN] = -BIAS / 2

net.save()
