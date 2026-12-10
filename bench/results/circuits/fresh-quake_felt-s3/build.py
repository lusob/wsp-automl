"""build.py — hand-written 'Did You Feel It?' circuit.

Layer 1: hinges on raw features + "how far outside this edge" units for geographic boxes.
Layer 2: pass-through of the hinges, and one box detector per region = relu(1 - sum of violations).
Output : s = log-odds of felt, split as (+s/2, -s/2).
"""
import numpy as np
import lib

# name: (lat_lo, lat_hi, lon_lo, lon_hi, edge fade in degrees, log-odds boost)
BOXES = {
    # US regions: dense population + DYFI is a US system, so even M2.5-3 gets reports
    "California/Nevada": (32.3, 42, -124.6, -114, 0.5, 6.3),
    "Pacific Northwest": (42, 49, -124.6, -114, 0.5, 5.2),
    "US interior and east": (31, 49, -114, -67, 0.5, 4.8),
    "Permian basin (sparsely populated, correction)": (31, 32.8, -105, -101, 0.5, -0.8),
    "Hawaii": (18.7, 20.6, -156.6, -154.6, 0.4, 5.8),
    "Southcentral Alaska": (59.5, 65.5, -153, -146, 0.5, 3.4),
    "Puerto Rico": (17.6, 18.8, -67.6, -65.2, 0.4, 3.4),
    # populated seismic belts elsewhere: modest boost, still needs M ~4.7+
    "Japan": (31, 42, 130, 142, 2, 1.1),
    "Indonesia/Philippines": (-10, 19, 95, 127, 2, 1.1),
    "Taiwan": (22, 25.5, 120, 122.5, 1, 1.0),
    "Mediterranean/Turkey/W Iran": (34, 45, 10, 50, 2, 1.4),
    "Pakistan/N India/Nepal": (24, 38, 66, 90, 2, 1.2),
    "Andes": (-38, -5, -79, -66, 2, 1.1),
    "Mexico/Central America": (8, 20, -105, -83, 2, 0.9),
    "New Zealand": (-42, -36, 173, 178, 1, 1.0),
}

# name: (feature, raw threshold, above?, raw units per 1.0 of activation, log-odds per activation)
HINGES = {
    "magnitude above 2 (per unit)": ("magnitude", 2.0, True, 1.0, 1.6),
    "depth beyond 60 km (per 100 km)": ("depth_km", 60, True, 100.0, -0.6),
    "nearest station closer than 1 deg": ("nearest_station_deg", 1.0, False, 1.0, 0.4),
    "nearest station beyond 1 deg (remote/offshore)": ("nearest_station_deg", 1.0, True, 1.0, -0.4),
    "nearest station beyond 5 deg (caps remoteness)": ("nearest_station_deg", 5.0, True, 1.0, 0.4),
    "stations above 60 (per 60)": ("n_stations", 60, True, 60.0, 0.4),
    "stations above 150 (caps station effect)": ("n_stations", 150, True, 60.0, -0.4),
}
# typical M4.5, ~1 deg from a station, outside any populated box: log-odds -1.5
BIAS = -1.5 - 1.6 * (4.5 - 2.0)

net = lib.Net([64, len(HINGES) + len(BOXES)], act="relu")
out = net.W[2]
n1 = 0


def ramp(name, thr, above, width, text):
    """Layer-1 unit = relu((x - thr)/width) in raw units (or mirrored)."""
    global n1
    u = n1
    n1 += 1
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, 1.0 / width), above=above)
    net.describe(0, u, text)
    return u


for k, (text, (name, thr, above, width, w)) in enumerate(HINGES.items()):
    u = ramp(name, thr, above, width, text)
    net.W[1][k, u] = 1.0
    net.describe(1, k, "pass-through: " + text)
    out[0, k], out[1, k] = w / 2, -w / 2

edges = {}


def outside(name, edge, above, fade):
    """Shared unit: distance outside an edge; 0.5 exactly on the edge, so adjacent boxes blend to 1."""
    key = (name, edge, above, fade)
    if key not in edges:
        thr = edge - fade / 2 if above else edge + fade / 2
        side = "north/east" if above else "south/west"
        edges[key] = ramp(name, thr, above, fade, f"{name} {side} of {edge}")
    return edges[key]


for i, (region, (la0, la1, lo0, lo1, fade, w)) in enumerate(BOXES.items()):
    k = len(HINGES) + i
    for u in (outside("latitude", la0, False, fade), outside("latitude", la1, True, fade),
              outside("longitude", lo0, False, fade), outside("longitude", lo1, True, fade)):
        net.W[1][k, u] = -1.0
    net.b[1][k] = 1.0
    net.describe(1, k, f"inside region: {region}")
    out[0, k], out[1, k] = w / 2, -w / 2

net.b[2][:] = [BIAS / 2, -BIAS / 2]
net.save()
