"""build.py — hand-written 'was it felt?' circuit.

Layer 1: hinges in raw units (degrees, km, magnitude).
Layer 2: region boxes  relu(1 - sum of degrees outside the box)  in [0, 1], plus pass-throughs.
Read-out: log-odds(felt) = magnitude curve + regional reporting offset - depth - remoteness.
All offsets are seismological priors (who lives there / who uses DYFI), not fitted values.
"""
import numpy as np
import lib

LAT, LON = "latitude", "longitude"
net = lib.Net([64, 32], act="relu")
W0, b0 = net.W[0], net.b[0]
W1, b1 = net.W[1], net.b[1]
W2, b2 = net.W[2], net.b[2]

cache = {}


def ramp(col, thr, above=True):
    """Layer-1 unit = raw units of `col` above (or below) thr; identical ramps are shared."""
    key = (col, thr, above)
    if key not in cache:
        u = len(cache)
        lib.hinge(net, 0, u, col, thr, scale=lib.per_raw(col, 1.0), above=above)
        net.describe(0, u, f"{col} {'above' if above else 'below'} {thr} (raw units)")
        cache[key] = u
    return cache[key]


score = []  # (layer-2 unit, contribution to log-odds of felt)


def add(text, weight, inputs, bias=0.0):
    v = len(score)
    for u, w in inputs:
        W1[v, u] += w
    b1[v] = bias
    net.describe(1, v, text)
    score.append((v, weight))


def box(name, weight, lat=(None, None), lon=(None, None)):
    """1 inside the lat/lon box, fading to 0 one degree outside."""
    edges = []
    for col, (lo, hi) in ((LAT, lat), (LON, lon)):
        if lo is not None:
            edges.append((ramp(col, lo, above=False), -1.0))
        if hi is not None:
            edges.append((ramp(col, hi, above=True), -1.0))
    add(f"region: {name}", weight, edges, bias=1.0)


def linear(text, weight, col, thr, above=True):
    add(text, weight, [(ramp(col, thr, above), 1.0)])


# --- physics -------------------------------------------------------------
linear("magnitude above 2.4", 1.5, "magnitude", 2.4)
linear("magnitude above 5: widely felt", 1.0, "magnitude", 5.0)
linear("depth beyond 40 km weakens shaking", -0.004, "depth_km", 40)
linear("nearest station > 3 deg: remote", -0.12, "nearest_station_deg", 3)
linear("azimuthal gap > 150: offshore / edge of network", -0.006, "azimuthal_gap_deg", 150)
linear("more than 80 stations: big, well-recorded event", 0.006, "n_stations", 80)

# --- US regions: DYFI is heavily used, small events get reports -----------
box("contiguous US", 5.05, (32, 49.2), (-124.4, -66))
box("Texas / Gulf coast", 5.05, (26, 31), (-105, -80))
box("West Texas oil field, sparse population", -2.0, (30.5, 33), (-105, -100.5))
box("Hawaii", 4.05, (18.5, 22.5), (-160.5, -154.5))
box("Puerto Rico", 2.55, (17.3, 19.2), (-68.5, -64.5))
box("Alaska / Aleutians, mostly empty", 1.5, (51, None), (None, -130))
box("Anchorage / south-central Alaska", 1.8, (59.5, 62.5), (-153, -147.5))

# --- populated regions elsewhere ------------------------------------------
box("Mediterranean / Turkey", 1.9, (35, 47), (-10, 46))
box("Iran - Himalaya - Sichuan", 1.3, (24, 42), (47, 106))
box("Philippines / Taiwan", 0.8, (5, 25), (119, 127))
box("western Indonesia", 0.4, (-10, 5), (95, 125))
box("Japan", 1.0, (31, 42), (130, 141.5))
box("Andes / northern South America", 1.4, (-36, 11), (-79, -66))
box("southern Mexico / Central America", 0.5, (8, 19.2), (-105, -83))
box("New Zealand", 1.5, (-43, -36), (173, None))

# --- empty ocean ----------------------------------------------------------
box("Tonga / Kermadec", -1.0, (-36, -14), (None, -172))
box("Fiji side of the date line", -1.0, (-36, -14), (176, None))
box("mid-Atlantic ridge", -1.2, (None, 36), (-45, -12))
linear("degrees south of 43S: southern ocean", -0.15, LAT, -43, above=False)

# --- read-out: log-odds split evenly between the two logits ---------------
for v, w in score:
    W2[0, v] = +w / 2
    W2[1, v] = -w / 2
# shallow M4.5 in an average foreign location: log-odds -1.6 (about 17% felt)
base = -1.6 - 1.5 * (4.5 - 2.4)
b2[0], b2[1] = base / 2, -base / 2

print(f"layer-1 units used: {len(cache)}, layer-2 units used: {len(score)}")
net.save()
