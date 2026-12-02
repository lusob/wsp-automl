"""build.py — hand-written additive risk score for Pima diabetes.

Each feature contributes a piecewise-linear log-odds curve read off the training bin rates
(shrunk because features overlap). Each curve is made of relu hinges in layer 1; the output
logit for 'tested_positive' is the sum of curves + intercept; 'tested_negative' logit is 0.
"""
import numpy as np
import lib

net = lib.Net([40], act="relu")
W0, b0, W1, b1 = net.W[0], net.b[0], net.W[1], net.b[1]
POS = 1
u = 0
INTERCEPT = -0.32  # -0.62 + 0.3 (try 1 under-called positives); log(140/262): prior; curves are roughly centred on a typical patient


def hinge_unit(name, thr, coef_raw, above=True, text=""):
    """Unit = relu(+-(z - z(thr))); output adds coef_raw per raw unit beyond thr."""
    global u
    lib.hinge(net, 0, u, name, thr, scale=1.0, above=above)
    W1[POS, u] = lib.per_raw(name, coef_raw)
    net.describe(0, u, text or f"{name} {'above' if above else 'below'} {thr} (ramp)")
    u += 1


def curve(name, knots):
    """Flat-left, flat-right piecewise-linear log-odds curve through knots [(x, y), ...]."""
    global INTERCEPT
    INTERCEPT += knots[0][1]
    prev = 0.0
    for k in range(len(knots)):
        x, yv = knots[k]
        slope = (knots[k + 1][1] - yv) / (knots[k + 1][0] - x) if k + 1 < len(knots) else 0.0
        hinge_unit(name, x, slope - prev, text=f"{name} curve knot at {x}: slope change {slope - prev:+.3f}/unit")
        prev = slope


def band(name, lo0, lo1, hi0, hi1, value, label):
    """Adds `value` when lo1 <= x <= hi0, ramping in on [lo0, lo1] and out on [hi0, hi1]."""
    hinge_unit(name, lo0, value / (lo1 - lo0), text=f"{label}: ramp in from {lo0}")
    hinge_unit(name, lo1, -value / (lo1 - lo0), text=f"{label}: ramp-in cap at {lo1}")
    hinge_unit(name, hi0, -value / (hi1 - hi0), text=f"{label}: ramp out from {hi0}")
    hinge_unit(name, hi1, value / (hi1 - hi0), text=f"{label}: ramp-out cap at {hi1}")


# Glucose: the dominant signal. <100 very low risk, steady rise to ~165.
curve("plas", [(97, -1.6), (108, -0.3), (130, 0.0), (165, 1.3)])
# plas == 0 means missing: undo the 'very low glucose' penalty (back to ~median contribution).
hinge_unit("plas", 40, 1.4 / 40, above=False, text="plas below 40 = missing value: cancels low-glucose penalty")
# BMI: <27 strongly protective, plateau 30-40, extra risk when very obese.
curve("mass", [(24, -1.2), (29.5, 0.1), (40, 0.4), (46, 0.8)])
hinge_unit("mass", 12, 1.3 / 12, above=False, text="mass below 12 = missing value: cancels low-BMI penalty")
# Age: young (<25) low risk, peak 35-50, declining after 55.
curve("age", [(23, -0.75), (33, 0.35), (45, 0.65), (55, 0.35), (65, -0.2)])
# Pedigree: family history raises risk up to ~0.85.
curve("pedi", [(0.15, -0.5), (0.45, -0.1), (0.85, 0.5)])
# Pregnancies: small extra effect beyond age.
curve("preg", [(1.5, -0.15), (7, 0.3)])
# Measured-but-low insulin (1..100) -> clearly lower risk (0 = not measured is neutral).
band("insu", 0, 15, 90, 120, -1.1, "insu measured and low")
# Measured low diastolic pressure (1..60) -> lower risk.
band("pres", 0, 10, 58, 68, -0.8, "pres measured and low")
# Measured thin skinfold (1..15) -> lower risk.
band("skin", 0, 5, 15, 22, -0.3, "skin measured and thin")

b1[POS] = INTERCEPT
print("units used:", u)
net.save()
