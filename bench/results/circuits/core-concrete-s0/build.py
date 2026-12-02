"""build.py — hand-written concrete-strength network (Abrams' law in log space).

log(strength) = ln(A) + ln(L) - ln(water) + ln g(age) + pozzolan age corrections
  L = cement + 0.8*slag + 0.4*flyash - 0.55*water   (so L/water = binder/water - 0.55)
Layer 1: piecewise-linear pieces of each log term (hinges on raw linear combos).
Layer 2: hinges on the summed log score s, read out as a piecewise-linear exp(s).
"""
import numpy as np
import lib

FEAT = {k: lib.FEATURES[i] for i, k in enumerate(["cem", "slag", "fa", "w", "sp", "ca", "fag", "age"])}
MEAN = {k: lib.spec["features"][i]["mean"] for i, k in enumerate(FEAT)}
STD = {k: lib.spec["features"][i]["std"] for i, k in enumerate(FEAT)}

# ---- hand-set physical constants (from domain knowledge + descriptive group stats) ----
A28 = 24.7                     # MPa per unit of (binder/water - 0.55) at 28 days
EFF = {"cem": 1.0, "slag": 0.8, "fa": 0.4, "w": -0.55}
LN_L_KNOTS = [60, 100, 150, 200, 275, 350, 450, 600]
LN_W_KNOTS = [120, 140, 160, 180, 200, 220, 240]
AGE_PTS = [(1, -1.6), (3, -0.65), (7, -0.46), (14, -0.13), (28, 0.0), (56, 0.11),
           (90, 0.26), (100, 0.30), (120, 0.32), (365, 0.32)]
FA_LATE, SLAG_LATE, SLAG_EARLY = 0.22, 0.12, -0.08   # log bonus per 100 kg
# read-out calibration: Abrams estimate -> strength (from the pred-vs-true bin means; strong mixes plateau ~70 MPa)
SAT = [(2, 1.7), (4, 3.5), (7, 6.3), (10, 9.2), (16, 16), (25, 25.5), (35, 35.5), (44, 44), (54, 52),
       (64, 59), (75, 64), (85, 67), (100, 70)]
SP_ON, SP_HIGH = 0.14, -0.012          # log gain when superplasticizer present; per kg above 12
SLAG_NOSP, FA_NOSP = -0.13, 0.12       # log effect per 100 kg of slag / fly ash when no superplasticizer
FA_EXCESS = -0.4                       # log effect per 100 kg of fly ash beyond the cement content
Y_KNOTS = [k for k, _ in SAT]


def sat(y):
    return dict(SAT)[y]


H1 = 40
net = lib.Net([H1, len(Y_KNOTS)], act="relu")
W0, b0 = net.W[0], net.b[0]
s_w = np.zeros(H1)      # weight of each layer-1 unit in the log score s
s_b = np.log(A28)       # constant part of s
u = 0


def combo_unit(coefs, const, desc, weight):
    """layer-1 unit = relu(sum coefs[k]*raw_k + const); contributes weight*unit to s."""
    global u
    for k, a in coefs.items():
        W0[u, lib.feat(FEAT[k])] = a * STD[k]
        b0[u] += a * MEAN[k]
    b0[u] += const
    s_w[u] = weight
    net.describe(0, u, desc)
    u += 1


def curve(coefs, pts, name):
    """piecewise-linear f(v) through pts (v=knot, f), v = linear combo of raw inputs; clamped below first knot."""
    global s_b
    s_b += pts[0][1]
    prev = 0.0
    for i, (k, f) in enumerate(pts):
        if i + 1 < len(pts):
            slope = (pts[i + 1][1] - f) / (pts[i + 1][0] - k)
        else:
            slope = prev  # keep last slope beyond last knot
        if slope != prev:
            combo_unit(coefs, -k, f"{name} hinge at {k:g} (slope change {slope - prev:+.4f})", slope - prev)
        prev = slope


# ln L where L = effective binder - 0.55*water
curve(EFF, [(k, np.log(k)) for k in LN_L_KNOTS], "ln(binder-0.55water)")
# -ln water
# very low water (<150) does not keep paying off (poor workability/compaction): curve turns back below 150
curve({"w": 1.0}, [(120, -np.log(165)), (140, -np.log(150)), (150, -np.log(150))] +
      [(k, -np.log(k)) for k in LN_W_KNOTS if k > 150], "-ln(water)")
# ln age factor
curve({"age": 1.0}, AGE_PTS, "ln age-gain")
# pozzolan late gain (age>=56): relu(P/100 + age-50) - relu(age-50) = P/100 exactly for age>=56, 0 for age<=28
combo_unit({"fa": 0.01, "age": 1.0}, -50, "fly ash/100 + (age-50): late fly-ash gain carrier", FA_LATE)
combo_unit({"slag": 0.01, "age": 1.0}, -50, "slag/100 + (age-50): late slag gain carrier", SLAG_LATE)
combo_unit({"age": 1.0}, -50, "age-50 (cancels the age part of the two late carriers)", -(FA_LATE + SLAG_LATE))
# slag early slowness (age<=7): relu(slag/100 + 10-age) - relu(10-age)
combo_unit({"slag": 0.01, "age": -1.0}, 10, "slag/100 + (10-age): early slag deficit carrier", SLAG_EARLY)
combo_unit({"age": -1.0}, 10, "10-age (cancels the age part of the early carrier)", -SLAG_EARLY)
# superplasticizer presence step: relu(sp/2) - relu(sp/2 - 1) = clamp(sp/2, 0, 1)
combo_unit({"sp": 0.5}, 0, "sp/2 (superplasticizer-present ramp, up part)", SP_ON)
combo_unit({"sp": 0.5}, -1, "sp/2 - 1 (caps the SP-present ramp at 1)", -SP_ON)
combo_unit({"sp": 1.0}, -12, "superplasticizer above 12 kg (overdosed, very low-water mixes)", SP_HIGH)
# pozzolan x no-superplasticizer gates: relu(P/100 - 10*sp) is P/100 only when sp == 0
combo_unit({"slag": 0.01, "sp": -10.0}, 0, "slag/100 when no superplasticizer (poorly activated slag)", SLAG_NOSP)
combo_unit({"fa": 0.01, "sp": -10.0}, 0, "fly ash/100 when no superplasticizer", FA_NOSP)
# fly ash in excess of cement: not enough lime to react it
combo_unit({"fa": 0.01, "cem": -0.01}, 0, "(fly ash - cement)/100 when positive (unreacted fly ash)", FA_EXCESS)
assert u <= H1, u

# ---- layer 2: hinges on s at ln(Y_KNOTS); output interpolates sat(exp(s)) ----
W1, b1 = net.W[1], net.b[1]
W2, b2 = net.W[2], net.b[2]
b2[0] = sat(Y_KNOTS[0])
prev = 0.0
for i, y in enumerate(Y_KNOTS):
    W1[i, :] = s_w
    b1[i] = s_b - np.log(y)
    if i + 1 < len(Y_KNOTS):
        slope = (sat(Y_KNOTS[i + 1]) - sat(y)) / (np.log(Y_KNOTS[i + 1]) - np.log(y))
    else:
        slope = prev
    W2[0, i] = slope - prev
    prev = slope
    net.describe(1, i, f"log-strength score above ln({y}) — exp() read-out segment")

net.save()
