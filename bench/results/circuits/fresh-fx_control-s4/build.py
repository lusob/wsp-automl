"""build.py — hand-written FX mean-reversion circuit."""
import numpy as np
import lib

net = lib.Net([2], act="tanh")

# Unit 0: sign-like detector of the 20-day trend, centred on "no move" (raw 0%), saturating after ~1%.
lib.hinge(net, 0, 0, "ret_20d_pct", 0.0, scale=2.5)
net.describe(0, 0, "20-day euro trend: +1 = euro has risen over 20 days, -1 = has fallen")

# Unit 1: the same for the 5-day move, gentler; only a minor vote.
lib.hinge(net, 0, 1, "ret_5d_pct", 0.0, scale=1.0)
net.describe(0, 1, "5-day euro move: +1 = euro has risen over the week, -1 = has fallen")

# Read-out: mean reversion. Logit gap (up - down) = -1.2*trend20 - W5*move5
W20, W5 = 1.2, 0.3
net.W[1][0] = [+W20 / 2, +W5 / 2]   # down
net.W[1][1] = [-W20 / 2, -W5 / 2]   # up
net.save()
