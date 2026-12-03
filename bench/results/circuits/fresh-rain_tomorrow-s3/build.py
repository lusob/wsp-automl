"""build.py — hand-written rain-tomorrow classifier (see CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([5], act="relu")
W, b = net.W[0], net.b[0]
F = lib.feat

# --- Moist-overcast score S (z units): cloud + humidity + 0.5*rain hours - 0.5*solar.
# Positive S = grey, humid, rainy, dim day -> rain likely tomorrow. Split into a relu pair.
s = np.zeros(lib.N_IN)
s[F("cloud_cover_pct")] = 1.0
s[F("humidity_mean_pct")] = 1.0
s[F("precip_hours_today")] = 0.5
s[F("solar_radiation_mj_m2")] = -0.5
W[0], b[0] = s, 0.0
W[1], b[1] = -s, 0.0
net.describe(0, 0, "moist-overcast score S>0 (cloud+humidity+0.5 rain hours-0.5 solar, z units)")
net.describe(0, 1, "dry-clear score -S>0 (mirror of unit 0)")

# --- Sharp pressure fall: ramp of 1 per hPa below -4 hPa/24h (approaching storm).
lib.hinge(net, 0, 2, "pressure_change_24h_hpa", -4.0, scale=lib.per_raw("pressure_change_24h_hpa", 1.0), above=False)
net.describe(0, 2, "pressure falling faster than 4 hPa/24h (1 per hPa)")

# --- Deep low with moist air: V = 2*(1007.5 - p) + (humidity - 50)/10, clipped to [0,3] via units 3-4.
def lowp(unit, offset):
    W[unit, F("pressure_msl_hpa")] = -lib.per_raw("pressure_msl_hpa", 2.0)
    W[unit, F("humidity_mean_pct")] = lib.per_raw("humidity_mean_pct", 0.1)
    p0 = lib.raw("pressure_msl_hpa", 0.0)
    h0 = lib.raw("humidity_mean_pct", 0.0)
    b[unit] = 2.0 * (1007.5 - p0) + (h0 - 50.0) / 10.0 - offset
lowp(3, 0.0)
lowp(4, 3.0)
net.describe(0, 3, "deep low pressure (<~1007 hPa) in non-desert air: ramp")
net.describe(0, 4, "same ramp minus 3 (subtracted to clip the low-pressure signal at 3)")

# --- Read-out: logit_rain - logit_dry = 0.9*S + 0.6*fall + (low clipped)
Wo, bo = net.W[1], net.b[1]
DRY, RAIN = 0, 1
Wo[RAIN, 0] = 0.9
Wo[DRY, 1] = 0.9
Wo[RAIN, 2] = 0.6
Wo[RAIN, 3] = 1.0
Wo[RAIN, 4] = -1.0
bo[:] = 0.0

net.save()
