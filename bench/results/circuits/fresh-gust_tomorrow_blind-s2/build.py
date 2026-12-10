"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([4], act="relu")
F = lib.feat

# --- Units 0/1: linear risk score for class c1 (z units), passed through a relu pair ---
# main signals: low f2 and f14 (strongly correlated pair, averaged), low f7
w = np.zeros(lib.N_IN)
w[F("f2")] = -0.5
w[F("f14")] = -0.5
w[F("f7")] = -0.6
# secondary signals: high f3, low f10, high f6 lean c1
w[F("f3")] = 0.3
w[F("f10")] = -0.3
w[F("f6")] = 0.2
# c1 mean score ~ +1.8, c0 mean ~ -0.8; threshold tilted toward the c0 majority
thr = 0.55

net.W[0][0] = w
net.b[0][0] = -thr
net.W[0][1] = -w
net.b[0][1] = thr
net.describe(0, 0, "relu(score - 0.55): evidence for c1 (low f2/f14/f7/f10, high f3/f6)")
net.describe(0, 1, "relu(0.55 - score): evidence for c0 (high f2/f14/f7/f10, low f3/f6)")

# --- Units 2/3: saturating gate 'f2 clearly high' = clamp((f2 - 37.05) / 0.25, 0, 1) ---
# no training c1 has f2 above 37.06; the gate ramps from 37.05 to 37.30
j2 = F("f2")
lo, width = 37.05, 0.25
s = lib.per_raw("f2", 1.0 / width)          # z-weight giving slope 1 per `width` raw units
net.W[0][2, j2] = s
net.b[0][2] = -s * lib.z("f2", lo)
net.W[0][3, j2] = s
net.b[0][3] = -s * lib.z("f2", lo) - 1.0
net.describe(0, 2, "ramp: f2 above 37.05 (reaches 1 at 37.30)")
net.describe(0, 3, "ramp: f2 above 37.30 (subtracted from unit 2 to saturate the gate at 1)")

# --- Read-out: logit_c1 - logit_c0 = k*(score - thr) - G*gate, split symmetrically ---
k, G = 2.5, 3.0
d = np.array([k, -k, -G, G])   # contribution to (logit1 - logit0)
net.W[1][1] = d / 2
net.W[1][0] = -d / 2
net.save()
