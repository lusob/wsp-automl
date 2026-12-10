"""build.py — two hand-written c0 rules on top of a c1 default."""
import lib

net = lib.Net([8, 2], act="relu")


def soft_step(u, name, off, on, text):
    """Units u, u+1: h[u] - h[u+1] is 0 at raw value `off`, 1 at `on`, clipped and linear between."""
    above = on > off
    scale = 1.0 / abs(lib.z(name, on) - lib.z(name, off))
    lib.hinge(net, 0, u, name, off, scale=scale, above=above)
    lib.hinge(net, 0, u + 1, name, on, scale=scale, above=above)
    net.describe(0, u, f"{text}: ramp from {name}={off} (reaches 1 at {on})")
    net.describe(0, u + 1, f"{text}: saturation, subtracted past {name}={on}")


soft_step(0, "f6", -31.84, -31.70, "f6 high")
soft_step(2, "f5", -28.45, -28.10, "f5 at its usual ceiling")
soft_step(4, "f4", 19.65, 19.35, "f4 low")
soft_step(6, "f5", -31.0, -30.0, "f5 not extreme")


def both(unit, a, b, text):
    """Layer-2 AND of two soft steps: relu(step_a + step_b - 1)."""
    for u in (a, b):
        net.W[1][unit, u] = 1.0
        net.W[1][unit, u + 1] = -1.0
    net.b[1][unit] = -1.0
    net.describe(1, unit, text)


both(0, 0, 2, "rule A: f6 high AND f5 at its ceiling -> c0")
both(1, 4, 6, "rule B: f4 low AND f5 not extreme -> c0")

# logit(c1) - logit(c0) = 2.2 by default, about -1.4 when one rule fires fully.
# Modest on purpose: each rule rests on only 3-5 rows.
net.b[2][:] = [-1.1, 1.1]
net.W[2][0, :] = [1.8, 1.8]
net.W[2][1, :] = [-1.8, -1.8]

net.save()
