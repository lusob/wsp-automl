"""build.py — hand-written rain-tomorrow circuit (see CIRCUIT.md)."""
import numpy as np
import lib

S = {f["name"]: f["std"] for f in lib.spec["features"] if f["kind"] == "numeric"}
net = lib.Net([12, 9], act="relu")
W0, b0 = net.W[0], net.b[0]


def ramp(u, name, thr, above=True):
    """unit = relu(x - thr) (above) or relu(thr - x), slope 1 per RAW unit."""
    lib.hinge(net, 0, u, name, thr, scale=S[name], above=above)


# --- persistence: hours of rain today (clipped steps) ---
ramp(0, "precip_hours_today", 3); ramp(1, "precip_hours_today", 4)     # u0-u1 = [ph >= 4]
ramp(2, "precip_hours_today", 11); ramp(3, "precip_hours_today", 12)   # u2-u3 = [ph >= 12]
net.describe(0, 0, "ramp: rain hours above 3 (paired with u1 -> step 'rained >=4 h today')")
net.describe(0, 1, "ramp: rain hours above 4 (subtracted from u0)")
net.describe(0, 2, "ramp: rain hours above 11 (paired with u3 -> step 'rained >=12 h, persistent system')")
net.describe(0, 3, "ramp: rain hours above 12 (subtracted from u2)")

# --- moisture/instability risk score (linear, offset keeps relu in its linear part) ---
OFF = 10.0
coef = {"humidity_mean_pct": (0.08, 70), "cloud_cover_pct": (0.02, 50), "wind_max_kmh": (0.12, 14)}
b0[4] = OFF
for name, (slope, centre) in coef.items():
    W0[4, lib.feat(name)] = lib.per_raw(name, slope)
    b0[4] += slope * (lib.spec["features"][lib.feat(name)]["mean"] - centre)
net.describe(0, 4, "moisture score +10: 0.08/% humidity above 70, 0.02/% cloud above 50, 0.12/(km/h) wind above 14")

# --- pressure tendency, clipped to [-3, +3] hPa ---
ramp(5, "pressure_change_24h_hpa", -3); ramp(6, "pressure_change_24h_hpa", 3)
net.describe(0, 5, "pressure change above -3 hPa (u5-u6-3 = tendency clipped to +-3)")
net.describe(0, 6, "pressure change above +3 hPa (clip)")

# --- tropics: abs latitude below ~24 ---
ramp(7, "abs_latitude", 25, above=False); ramp(8, "abs_latitude", 24, above=False)
net.describe(0, 7, "latitude below 25 (paired with u8 -> step 'tropical station')")
net.describe(0, 8, "latitude below 24 (subtracted from u7)")

# --- rising-pressure step: tendency >= 2 hPa ---
ramp(9, "pressure_change_24h_hpa", 1.5); ramp(10, "pressure_change_24h_hpa", 2)
for u in (9, 10):
    W0[u] *= 2; b0[u] *= 2                       # slope 2 per hPa -> u9-u10 = clip(2*(dp-1.5), 0, 1)
net.describe(0, 9, "pressure rising above 1.5 hPa (paired with u10 -> step 'pressure rising >= 2 hPa')")
net.describe(0, 10, "pressure rising above 2 hPa (subtracted from u9)")

# --- layer 2: pass clean features through, plus clearing interactions ---
W1, b1 = net.W[1], net.b[1]
W1[0, 0], W1[0, 1] = 1, -1;   net.describe(1, 0, "step: rained >= 4 h today")
W1[1, 2], W1[1, 3] = 1, -1;   net.describe(1, 1, "step: rained >= 12 h today")
W1[2, 4] = 1;                 net.describe(1, 2, "moisture score (+10 offset)")
W1[3, 5], W1[3, 6] = 1, -1;   net.describe(1, 3, "pressure tendency clipped to [-3,3], +3 offset")
W1[4, 7], W1[4, 8] = 1, -1;   net.describe(1, 4, "step: tropical station (lat < 24)")
W1[5, 9], W1[5, 10] = 1, -1;  net.describe(1, 5, "step: pressure rising >= 2 hPa (unused in read-out)")
W1[6, [0, 1, 9, 10]] = [1, -1, 1, -1]; b1[6] = -1
net.describe(1, 6, "AND: rained >= 4 h today AND pressure rising >= 2 hPa (post-frontal clearing)")
W1[7, [2, 3, 9, 10]] = [1, -1, 1, -1]; b1[7] = -1
net.describe(1, 7, "AND: rained >= 12 h today AND pressure rising >= 2 hPa (long rain clearing)")

# --- deep low: absolute sea-level pressure below 1010 hPa (cyclone nearby) ---
ramp(11, "pressure_msl_hpa", 1010, above=False)
net.describe(0, 11, "sea-level pressure below 1010 hPa (hPa of deficit)")
W1[8, 11] = 1;                net.describe(1, 8, "pass-through: hPa below 1010 (deep low)")

# --- read-out: rain-minus-dry score S, split symmetrically over the two logits ---
w = np.zeros(9)
w[8] = 0.3      # deep low: +0.3 per hPa below 1010
w[0] = 1.2      # rained >= 4 h today: persistence
w[1] = 1.0      # rained >= 12 h: persistent system
w[2] = 1.0      # moisture score
w[3] = -0.35    # falling pressure -> rain
w[4] = -1.5     # tropical: showers rarely persist to next day
w[6] = -2.2     # clearing: cancel short-persistence bonus and lean dry
w[7] = -1.0     # clearing: cancel long-persistence bonus
bias = -OFF + 0.35 * 3 - 0.2    # cancel moisture offset; cancel +3 tendency offset; prior lean to dry
net.W[2][1] = w / 2; net.b[2][1] = bias / 2
net.W[2][0] = -w / 2; net.b[2][0] = -bias / 2
net.save()
