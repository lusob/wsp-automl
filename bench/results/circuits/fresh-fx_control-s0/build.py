"""build.py — two soft-step rules on top of a mild 'up' default (see CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([4], act="relu")


def soft_step_below(u, col, full, start):
    """Units u, u+1: (u) - (u+1) is 0 when col >= start, ramps to 1 at col <= full."""
    scale = 1.0 / (lib.z(col, start) - lib.z(col, full))
    lib.hinge(net, 0, u, col, start, scale=scale, above=False)
    lib.hinge(net, 0, u + 1, col, full, scale=scale, above=False)
    net.describe(0, u, f"{col} below {start} (ramp, reaches 1 at {full})")
    net.describe(0, u + 1, f"{col} below {full} (subtracted, caps unit {u} at 1)")


soft_step_below(0, "vol_20d_pct", full=0.13, start=0.17)   # quiet / pegged / managed currency
soft_step_below(2, "ret_5d_pct", full=-0.9, start=-0.7)    # euro sold off over the week

# evidence for "up" in log-odds; split evenly between the two logits
DEFAULT_UP, QUIET, FALLING = 0.7, -2.0, -1.5
evidence = np.array([QUIET, -QUIET, FALLING, -FALLING])
net.W[1][1] = evidence / 2
net.W[1][0] = -evidence / 2
net.b[1][:] = [-DEFAULT_UP / 2, DEFAULT_UP / 2]
net.save()
