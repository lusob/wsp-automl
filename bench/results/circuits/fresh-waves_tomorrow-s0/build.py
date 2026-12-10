"""build.py — hand-written wave forecast: persistence + wind-sea growth, compared with a threshold."""
import numpy as np
import lib

net = lib.Net([4, 4], act="relu")
WAVE, SWELL = "wave_height_max_today_m", "swell_height_max_today_m"
WIND = "wind_max_tomorrow_kmh"


def raw_hinge(u, name, thr):
    """unit u = relu(raw value - thr), in raw units."""
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, 1.0))


# Layer 1: physical ingredients in raw units
raw_hinge(0, WAVE, 0.0)
net.describe(0, 0, "today's max wave height (m)")
raw_hinge(1, SWELL, 0.0)
net.describe(0, 1, "today's max swell height (m), the part that persists")
raw_hinge(2, WIND, 25.0)
net.describe(0, 2, "tomorrow's wind above 25 km/h: wind sea starts to add height")
raw_hinge(3, WIND, 42.0)
net.describe(0, 3, "tomorrow's wind above 42 km/h: faster-than-linear wind-sea growth")

# Estimated max wave height tomorrow (m)
H_W = np.array([0.35, 0.40, 0.03, 0.04])
H_B = 0.35
CUT = 2.4    # decision height on this estimate
KNEE = 0.8   # beyond this margin (m) the evidence grows more slowly

# Layer 2: margin above / below the cut, with knees that limit over-confidence
for u, (sign, off, text) in enumerate([
    (+1, 0.0, "estimated height above the cut (m)"),
    (+1, KNEE, "estimated height far above the cut (flattens the logit)"),
    (-1, 0.0, "estimated height below the cut (m)"),
    (-1, KNEE, "estimated height far below the cut (flattens the logit)"),
]):
    net.W[1][u] = sign * H_W
    net.b[1][u] = sign * (H_B - CUT) - off
    net.describe(1, u, text)

# Read-out: logit difference = 5 per metre near the cut (forecast error ~0.35 m), 1 per metre past the knee
half = np.array([5.0, -4.0, -5.0, 4.0]) / 2
net.W[2][1] = half
net.W[2][0] = -half
net.save()
