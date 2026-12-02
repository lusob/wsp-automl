"""build.py — hand-written diabetes risk score (see CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([8], act="relu")

def ramp(u, name, thr, per_unit, desc):
    """relu(per_unit * (raw - thr)): contributes `per_unit` logit per raw unit above thr."""
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, per_unit))
    net.describe(0, u, desc)

# Layer 1: risk detectors, each already in logit units (read-out weight 1).
ramp(0, "plas", 100, 0.045, "glucose above 100 mg/dL: +0.045 logit per mg/dL")
ramp(1, "plas", 150, 0.040, "glucose above 150 (diabetic-range OGTT): extra +0.04/mg/dL")
ramp(2, "mass", 25, 0.080, "BMI above 25 (overweight): +0.08 per BMI point")
ramp(3, "age", 25, 0.040, "age above 25: +0.04 per year")
ramp(4, "pedi", 0.2, 1.0, "diabetes pedigree above 0.2: +1 per unit of family-history score")
ramp(5, "preg", 2, 0.080, "pregnancies above 2: +0.08 per pregnancy")
ramp(6, "pedi", 1.0, 1.0, "pedigree above 1.0 (read out with -1: caps pedigree risk at +0.8)")
ramp(7, "pres", 80, 0.030, "diastolic pressure above 80 (read out with -1: -0.03 per mmHg)")

# Read-out: logit(neg) = 0, logit(pos) = total risk - 2.7 (boundary at a typical
# 'plas 130, BMI 33, age 33' woman).
net.W[1][1, :] = 1.0
net.W[1][1, 6] = -1.0   # pedigree cap
net.W[1][1, 7] = -1.0   # high diastolic pressure lowers risk (as in Pima logistic models)
net.b[1][1] = -2.7

net.save()
