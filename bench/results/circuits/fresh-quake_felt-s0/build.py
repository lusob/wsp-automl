"""build.py — hand-written 'was it felt?' circuit.

score (log-odds of felt) = magnitude curve + region boosts - remote-ocean penalties + near-station - depth

Layer 1: hinges relu(x - knot) in raw units (degrees, magnitude units, ...), shared between regions.
Layer 2: one soft box per region. Distance outside an interval [lo, hi] is
         relu(lo - x) + relu(x - hi), and relu(lo - x) = relu(x - lo) - (x - lo), so every edge needs one hinge.
Gains are prior knowledge about where people file DYFI reports, not fitted values.
"""
import numpy as np
import lib

LAT, LON, MAG = "latitude", "longitude", "magnitude"

# name, lat_lo, lat_hi, lon_lo, lon_hi, gain (log-odds at M2.5), extra gain per magnitude unit, edge softness (deg)
REGIONS = [
    # US networks: small events are catalogued and the public reports them
    ("US West Coast", 32.4, 49, -124, -116, 3.3, 0.8, 0.8),
    ("US Mountain West", 36.5, 49, -116, -105, 2.3, 1.5, 0.6),
    ("West Texas / New Mexico", 27, 33.5, -105, -100, 1.4, 1.5, 0.6),
    ("Oklahoma / Kansas", 33.5, 39, -100, -94, 3.1, 1.0, 0.6),
    ("Eastern US", 30, 49, -94, -68, 4.2, 0.5, 0.6),
    ("Hawaii", 18.7, 20.5, -156.5, -154, 3.4, 0.8, 0.6),
    ("Puerto Rico", 17.7, 18.7, -68, -65.5, 1.3, 1.5, 0.6),
    ("South-central / interior Alaska", 59.3, None, -154, -145, 1.6, 1.6, 1.0),
    # rest of the world: only M4+ is catalogued
    ("Hispaniola", 17.7, 20.5, -73, -68, 1.0, 0.5, 0.6),
    ("Central America", 7.5, 15.5, -92, -82, 0.9, 0, 1),
    ("Costa Rica / Panama extra", 7.5, 11.5, -86, -82, 0.9, 0, 1),
    ("Southern Mexico", 15.5, 20.5, -105, -94, 0.8, 0, 1),
    ("Colombia / Ecuador / Venezuela", -4.5, 11.5, -82, -68, 1.8, 0, 1),
    ("Peru", -18.5, -4.5, -82, -69, 1.3, 0, 1),
    ("Chile / W Argentina", -36.5, -18.5, -73, -65.5, 1.5, 0, 1),
    ("Mediterranean / Europe", 33.5, 49, 8, 44, 2.0, 0, 1),
    ("Iran / Caucasus", 27, 39, 44, 62, 1.2, 0, 1),
    ("Pakistan / NW India / E Afghanistan", 30, 36.5, 62, 79, 1.2, 0, 1),
    ("India / Nepal", 7.5, 30, 70, 89, 2.6, 0, 1),
    ("Myanmar / Assam", 15.5, 27, 89, 98, 1.8, 0, 1),
    ("Taiwan", 20.5, 27, 120, 122, 1.3, 0, 1),
    ("Japan", 30, 43.5, 130, 142, 0.4, 0, 1),
    ("Philippines", 4.5, 18.7, 120, 127, 0.9, 0, 1),
    ("Sumatra / Java / Bali", -11, 4.5, 89, 120, 0.6, 0, 1),
    ("New Zealand", -48, -36.5, 165, None, 2.2, 0, 1),
    ("Australia", -36.5, -11, 114, 152, 2.0, 0, 1),
]
# same columns; subtracted: nobody lives there or nobody reports to USGS
REMOTE = [
    ("Mid-Atlantic ridge", None, 59.3, -47, -13, 2.5, 0, 3),
    ("Tonga / Kermadec", -36.5, -11, None, -170, 1.8, 0, 3),
    ("Vanuatu / Fiji / Loyalty", -36.5, -11, 165, None, 0.9, 0, 2),
    ("PNG / Solomons", -11, 4.5, 142, 165, 0.7, 0, 2),
    ("Southern Ocean", None, -48, None, None, 2.0, 0, 3),
    ("East Pacific Rise", None, 4.5, -124, -86, 2.0, 0, 2),
    ("Kurils / Kamchatka", 43.5, 59.3, 142, None, 0.8, 0, 2),
    ("Aleutians", 49, 59.3, None, -160, 0.5, 0, 2),
    ("Indian Ocean", None, -11, 44, 98, 1.8, 0, 2),
    ("Izu-Bonin / Marianas", 11.5, 30, 142, 165, 0.7, 0, 1),
]
BOXES = [(r, +1.0) for r in REGIONS] + [(r, -1.0) for r in REMOTE]

lats = sorted({v for r, _ in BOXES for v in r[1:3] if v is not None})
lons = sorted({v for r, _ in BOXES for v in r[3:5] if v is not None})
hinges = ([(LAT, -90)] + [(LAT, v) for v in lats] + [(LON, -180)] + [(LON, v) for v in lons]
          + [(MAG, 2.0), (MAG, 4.0), (MAG, 4.6), ("depth_km", 70), ("nearest_station_deg", 1.5)])
print("layer-1 units:", len(hinges), " layer-2 units:", len(BOXES) + 4)

net = lib.Net([len(hinges), len(BOXES) + 4], act="relu")
U = {}
for u, (name, knot) in enumerate(hinges):
    above = name != "nearest_station_deg"
    lib.hinge(net, 0, u, name, knot, scale=lib.per_raw(name, 1.0), above=above)   # 1 per raw unit
    net.describe(0, u, f"{name} {'above' if above else 'below'} {knot} (raw units)")
    U[name, knot] = u

W1, b1, W2, b2 = net.W[1], net.b[1], net.W[2], net.b[2]


def readout(unit, weight):
    """Add weight * unit to the felt log-odds, split symmetrically over the two logits."""
    W2[0, unit] = weight / 2
    W2[1, unit] = -weight / 2


def subtract_outside(unit, name, origin, lo, hi, k):
    """unit -= k * (distance of x outside [lo, hi])"""
    if lo is not None:                       # relu(lo - x) = relu(x - lo) - (x - origin) + (lo - origin)
        W1[unit, U[name, lo]] -= k
        W1[unit, U[name, origin]] += k
        b1[unit] -= k * (lo - origin)
    if hi is not None:
        W1[unit, U[name, hi]] -= k


for i, ((name, la0, la1, lo0, lo1, gain, slope, soft), sign) in enumerate(BOXES):
    k = gain / soft
    b1[i] += gain - 0.5 * slope              # magnitude hinge starts at 2.0, gain is quoted at M2.5
    W1[i, U[MAG, 2.0]] += slope
    subtract_outside(i, LAT, -90, la0, la1, k)
    subtract_outside(i, LON, -180, lo0, lo1, k)
    readout(i, sign)
    net.describe(1, i, f"{'populated/reporting region' if sign > 0 else 'remote region'}: {name}")

n = len(BOXES)
# magnitude curve: shallow up to 4.6 (bigger but also more remote events), steep above
W1[n, U[MAG, 2.0]] = 1.0
readout(n, 0.5)
net.describe(1, n, "magnitude above 2.0")
W1[n + 1, U[MAG, 4.6]] = 1.0
readout(n + 1, 1.7)
net.describe(1, n + 1, "magnitude above 4.6 (felt widely)")
# deep events shake less
W1[n + 2, U["depth_km", 70]] = 0.01
readout(n + 2, -0.4)
net.describe(1, n + 2, "depth beyond 70 km, per 100 km")
# station close by AND M>=4: on land near infrastructure
W1[n + 3, U["nearest_station_deg", 1.5]] = 1.0
W1[n + 3, U[MAG, 2.0]] = 2.0                 # -2*relu(4 - M) = 2*(M - 2) - 2*relu(M - 4) - 4
W1[n + 3, U[MAG, 4.0]] = -2.0
b1[n + 3] = -4.0
readout(n + 3, 0.4)
net.describe(1, n + 3, "nearest station within 1.5 deg AND magnitude >= 4")

# prior: log-odds of felt for an M2.0 event nowhere in particular
b2[0], b2[1] = -2.95 / 2, 2.95 / 2
net.save()
