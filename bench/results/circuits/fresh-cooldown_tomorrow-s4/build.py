"""build.py — hand-written cold-front detector (see BRIEF.md, CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([8, 1], act="relu")


def step_pair(u, col, lo, hi, above=True):
    """Units u, u+1 such that (u - (u+1)) is a clipped 0->1 step across [lo, hi] (raw units).
    above=True: step up as x rises past lo..hi; above=False: step up as x falls below hi..lo."""
    k = 1.0 / (hi - lo)                      # slope per raw unit -> reaches 1 over the band
    w = lib.per_raw(col, k)
    j = lib.feat(col)
    if above:   # relu(k(x-lo)) - relu(k(x-hi))
        net.W[0][u, j], net.b[0][u] = w, -w * lib.z(col, lo)
        net.W[0][u + 1, j], net.b[0][u + 1] = w, -w * lib.z(col, hi)
    else:       # relu(k(hi-x)) - relu(k(lo-x))
        net.W[0][u, j], net.b[0][u] = -w, w * lib.z(col, hi)
        net.W[0][u + 1, j], net.b[0][u + 1] = -w, w * lib.z(col, lo)


# Layer 1: step detectors built from relu pairs
step_pair(0, "temp_max_change_24h_c", 0.8, 1.2, above=True)      # today warmed >= ~1 C
net.describe(0, 0, "ramp: today's max temp rose more than 0.8 C")
net.describe(0, 1, "ramp: rose more than 1.2 C (subtract -> step 'warmed ~1 C')")
step_pair(2, "pressure_change_24h_hpa", -1.2, -0.8, above=False)  # pressure falling >= ~1 hPa
net.describe(0, 2, "ramp: pressure fell more than 0.8 hPa in 24 h")
net.describe(0, 3, "ramp: fell more than 1.2 hPa (subtract -> step 'falling ~1 hPa')")
step_pair(4, "pressure_change_24h_hpa", -5.2, -4.8, above=False)  # very sharp fall (storm already overhead)
net.describe(0, 4, "ramp: pressure fell more than 4.8 hPa")
net.describe(0, 5, "ramp: fell more than 5.2 hPa (subtract -> step 'sharp storm fall, front arriving today')")
step_pair(6, "abs_latitude", 23.0, 27.0, above=True)              # extratropical (fronts exist)
net.describe(0, 6, "ramp: |latitude| above 23")
net.describe(0, 7, "ramp: |latitude| above 27 (subtract -> step 'outside tropics')")

# Layer 2: AND of (warmed) & (falling) & not(sharp fall) & (extratropical)
#   warm + fall - sharp + extratrop - 2  -> 1 only when all hold
net.W[1][0, :] = [1, -1, 1, -1, -1, 1, 1, -1]
net.b[1][0] = -2.0
net.describe(1, 0, "pre-frontal warm sector: warmed AND pressure falling moderately AND extratropical")

# Read-out: logit(cooler) - logit(not) = prior log(5/27) + 3 * front
net.W[2][0, 0] = 3.0
net.b[2][0] = np.log(5 / 27)
net.b[2][1] = 0.0

net.save()
