"""build.py — one saturating volatility ramp, hand-set.

Threshold: 0.345 (gap in the sorted training values between 0.325 and 0.360).
Slope/size: deliberately small; next-day FX direction is close to a coin flip.
"""
import lib

LO, HI = 0.245, 0.445      # ramp runs from LO to HI, centred on 0.345
SIZE = 1.2                 # total swing of the (up - down) logit: -0.6 .. +0.6

net = lib.Net([2], act="relu")
slope = 1.0 / (lib.z("vol_20d_pct", HI) - lib.z("vol_20d_pct", LO))

lib.hinge(net, 0, 0, "vol_20d_pct", LO, scale=slope)
net.describe(0, 0, "20d volatility above 0.245% (reaches 1 at 0.445%): pushes to up")
lib.hinge(net, 0, 1, "vol_20d_pct", HI, scale=slope)
net.describe(0, 1, "20d volatility above 0.445%: cancels unit 0 so the ramp saturates at 1")

# ramp = h0 - h1 in [0, 1]; up - down logit = SIZE * (ramp - 0.5)
down, up = 0, 1
net.W[1][up, 0], net.W[1][up, 1], net.b[1][up] = SIZE / 2, -SIZE / 2, -SIZE / 4
net.W[1][down, 0], net.W[1][down, 1], net.b[1][down] = -SIZE / 2, SIZE / 2, SIZE / 4

net.save()
