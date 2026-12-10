"""build.py — hand-written additive risk score for class c1.

margin = logit(c1) - logit(c0) = BIAS + sum(weight * unit)
"""
import lib

net = lib.Net([6], act="relu")
BIAS = -2.8          # f3 high (right of -8.5): 0 of 10 rows are c1, shrunk towards the prior
margin = {}          # unit -> contribution to the c1-vs-c0 margin per unit of activation


def ramp(u, name, start, end, weight, text):
    """Saturating 0->1 ramp from raw `start` to raw `end`, made of units u and u+1."""
    above = end > start
    scale = 1.0 / abs(lib.z(name, end) - lib.z(name, start))
    lib.hinge(net, 0, u, name, start, scale=scale, above=above)
    lib.hinge(net, 0, u + 1, name, end, scale=scale, above=above)
    net.describe(0, u, text)
    net.describe(0, u + 1, f"saturates unit {u} at 1 beyond {name}={end}")
    margin[u], margin[u + 1] = weight, -weight


def two_level(u, name, off, on, weight, text):
    """Indicator for a two-valued column: 0 at raw `off`, 1 at raw `on`."""
    scale = 1.0 / abs(lib.z(name, on) - lib.z(name, off))
    lib.hinge(net, 0, u, name, off, scale=scale, above=on > off)
    net.describe(0, u, text)
    margin[u] = weight


ramp(0, "f3", -8.5, -10.5, 2.2, "f3 low: 0 above -8.5, 1 below -10.5 (evidence for c1)")
two_level(2, "f6", -34.0104, -32.0761, -2.0, "f6 at its high level (evidence for c0)")
two_level(3, "f9", 10.1621, 22.9469, -1.0, "f9 at its high level (weak evidence for c0, one row)")
two_level(4, "f1", 44.1803, 41.5547, 0.5, "f1 at its low level (weak evidence for c1)")

# f7 in {L2, L5} together with low f3: relu(2*(L2 + L5) + lowness - 2), where lowness is
# linear in f3: 0 at -8.5, 1 at -12.5 (it stays below 2 over the observed range, so other levels give 0).
s = 1.0 / (lib.z("f3", -8.5) - lib.z("f3", -12.5))
net.W[0][5, lib.feat("f3")] = -s
net.W[0][5, lib.feat("f7=L2")] = 2.0
net.W[0][5, lib.feat("f7=L5")] = 2.0
net.b[0][5] = s * lib.z("f3", -8.5) - 2.0
net.describe(0, 5, "f7 is L2 or L5 AND f3 below -8.5, growing as f3 falls (evidence for c1)")
margin[5] = 0.9

for u, w in margin.items():      # split the margin symmetrically over the two logits
    net.W[1][1, u] = w / 2
    net.W[1][0, u] = -w / 2
net.b[1][1] = BIAS / 2
net.b[1][0] = -BIAS / 2

net.save()
