"""Hand-written felt/not-felt circuit.

Output: s = log-odds(felt), logits = (+s/2, -s/2).
Layer 1: hinges in raw units ("how far outside this edge").
Layer 2: box = relu(1 - sum of violations): 1 inside, 0 outside; ramps work the same way.
All contributions are domain priors, not fitted.
"""
import numpy as np
import lib

N2 = 24
net = lib.Net([64, N2], act="relu")
s_w = np.zeros(N2)   # contribution of each layer-2 unit to the log-odds of felt
u1 = 0               # next free layer-1 unit
u2 = 0               # next free layer-2 unit


def edge(col, thr, width, above):
    """Layer-1 hinge: 0 at thr, grows by 1 per `width` raw units beyond it."""
    global u1
    lib.hinge(net, 0, u1, col, thr, scale=lib.per_raw(col, 1.0 / width), above=above)
    net.describe(0, u1, f"{col} {'above' if above else 'below'} {thr} (1 per {width})")
    u1 += 1
    return u1 - 1


def unit2(inputs, bias, weight, text):
    """Layer-2 unit = relu(bias + sum w*h1), adding weight*unit to the log-odds."""
    global u2
    for i, w in inputs:
        net.W[1][u2, i] = w
    net.b[1][u2] = bias
    s_w[u2] = weight
    net.describe(1, u2, f"{text} (log-odds {weight:+.2f} per unit)")
    u2 += 1


def box(name, lat, lon, weight, soft=0.5):
    """Region detector; None = open side."""
    e = []
    for col, (lo, hi) in (("latitude", lat), ("longitude", lon)):
        if lo is not None:
            e.append((edge(col, lo, soft, False), -1.0))
        if hi is not None:
            e.append((edge(col, hi, soft, True), -1.0))
    unit2(e, 1.0, weight, f"in region: {name}")


def ramp(col, start, full, weight, text):
    """Saturating ramp: 0 at start, 1 from full onwards (full > start)."""
    unit2([(edge(col, full, full - start, False), -1.0)], 1.0, weight, text)


# --- magnitude, around a M4.5 event in an unremarkable place ---
BASE = -1.9
mag_hi = edge("magnitude", 4.5, 1.0, True)
mag_lo = edge("magnitude", 4.5, 1.0, False)
unit2([(mag_hi, 1.0)], 0.0, +1.9, "magnitude units above 4.5")
unit2([(mag_lo, 1.0)], 0.0, -1.3, "magnitude units below 4.5")

# --- is the epicentre near land / people? ---
near = edge("nearest_station_deg", 1.5, 1.5, False)
unit2([(near, 1.0), (mag_lo, -0.7)], 0.0, +1.8, "station close by AND magnitude not small")
ramp("nearest_station_deg", 2.0, 8.0, -1.5, "nearest station far away: remote or oceanic")
gap = edge("azimuthal_gap_deg", 180, 90.0, True)
unit2([(gap, 1.0)], 0.0, -0.45, "large azimuthal gap: offshore or edge of network")
ramp("n_stations", 50, 200, +0.45, "widely recorded event")
ramp("depth_km", 60, 250, -1.5, "deep event: weak shaking at surface")

# --- places where small events get DYFI reports ---
box("contiguous US", (33.3, 49.0), (-124.4, -67.0), +5.2, soft=0.3)
box("southernmost California", (32.2, 33.0), (-120.0, -114.5), +5.2, soft=0.3)
box("west Texas oil field (sparse population)", (30.0, 33.0), (-105.5, -98.0), +3.4, soft=0.3)
box("Hawaii", (18.5, 22.5), (-160.5, -154.5), +5.1)
box("Puerto Rico, on or near shore", (17.6, 18.7), (-67.6, -65.0), +3.2, soft=0.3)
box("south-central Alaska (Anchorage)", (59.5, 62.4), (-153.0, -147.5), +2.8, soft=0.4)

# --- populated seismic regions abroad ---
box("Himalaya / south Asia / west China", (23.0, 40.0), (66.0, 106.0), +0.8, soft=1.0)
box("Mediterranean / Turkey", (35.0, 46.0), (10.0, 45.0), +1.6, soft=1.0)
box("central and northern Chile", (-36.0, -18.0), (-73.0, -66.0), +1.0)
box("Taiwan", (21.5, 25.5), (119.5, 122.5), +0.9)
box("New Zealand", (-46.0, -36.0), (171.0, 179.0), +2.0)

# --- empty ocean ---
box("Mid-Atlantic ridge", (-60.0, 55.0), (-45.0, -12.0), -2.0, soft=2.0)
box("East Pacific rise", (None, 12.0), (-135.0, -88.0), -1.5, soft=2.0)
box("southern Indian Ocean", (None, -12.0), (40.0, 100.0), -1.5, soft=2.0)
ramp("longitude", 145.0, 150.0, -0.7, "remote western Pacific")
unit2([(edge("longitude", -173.0, 3.0, True), -1.0)], 1.0, -0.7, "Tonga / Kermadec / dateline")
unit2([(edge("latitude", -52.0, 5.0, True), -1.0)], 1.0, -1.5, "Southern Ocean")

assert u1 <= 64 and u2 == N2, (u1, u2)

# --- read-out ---
net.W[2][0] = s_w / 2
net.W[2][1] = -s_w / 2
net.b[2][:] = [BASE / 2, -BASE / 2]
net.save()
