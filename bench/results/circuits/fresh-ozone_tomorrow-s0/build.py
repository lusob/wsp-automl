"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Idea: logit(high) - logit(ok) = persistence term from today's ozone (clipped ramp)
      + photochemistry weather score (sunny, hot, calm, dry tomorrow -> more ozone).
"""
import numpy as np
import lib

H = 10
net = lib.Net([H], act="relu")
W0, b0 = net.W[0], net.b[0]


def set_raw_linear(u, terms, const=0.0, sign=1.0):
    """unit u = relu(sign * (const + sum slope*(raw_x - center)))  expressed on z inputs."""
    bias = sign * const
    for name, center, slope in terms:
        j = lib.feat(name)
        w = sign * lib.per_raw(name, slope)
        W0[u, j] += w
        bias += -w * lib.z(name, center)
    b0[u] = bias


# --- persistence: today's ozone, ramp from 50 to 175 ug/m3 (1 logit per 25 ug), clipped
set_raw_linear(0, [("ozone_max_today", 50, 1 / 25)])
net.describe(0, 0, "ozone today above 50 (1 per 25 ug/m3)")
set_raw_linear(1, [("ozone_max_today", 175, 1 / 25)])
net.describe(0, 1, "ozone today above 175 (cancels ramp -> clip; ignores extreme outliers)")

# --- weather drivers for tomorrow, each passed through as a relu(+)/relu(-) pair
drivers = [
    ("solar_radiation_tomorrow_mj_m2", 17, 1 / 7, "sunny tomorrow"),
    ("temp_max_tomorrow_c", 24, 1 / 8, "hot tomorrow"),
    ("wind_max_tomorrow_kmh", 14, -1 / 4, "calm tomorrow"),
    ("humidity_tomorrow_pct", 70, -1 / 15, "dry tomorrow"),
]
u = 2
pairs = []
for name, c, s, txt in drivers:
    set_raw_linear(u, [(name, c, s)], sign=+1)
    net.describe(0, u, f"{txt}: positive part of score on {name}")
    set_raw_linear(u + 1, [(name, c, s)], sign=-1)
    net.describe(0, u + 1, f"not {txt}: negative part of score on {name}")
    pairs.append((u, u + 1))
    u += 2

# --- read-out: logit[0]=high, logit[1]=ok (ok stays 0)
W1, b1 = net.W[1], net.b[1]
W1[0, 0], W1[0, 1] = 1.0, -1.0
for p, n in pairs:
    W1[0, p], W1[0, n] = 0.6, -0.6  # weather is a secondary modifier to persistence
b1[0] = -2.0 - 0.4  # centre ozone ramp at 100, plus prior log(13/19)

net.save()
