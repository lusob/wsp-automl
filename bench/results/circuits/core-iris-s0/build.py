"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

PL, PW = "petal length (cm)", "petal width (cm)"
iPL, iPW = lib.feat(PL), lib.feat(PW)
sPL, sPW = lib.spec["features"][iPL], lib.spec["features"][iPW]

net = lib.Net([4], act="relu")


def unit(u, wpl, wpw, c):
    """unit u = relu(wpl*PL_raw + wpw*PW_raw + c), written on z inputs."""
    net.W[0][u, iPL] = wpl * sPL["std"]
    net.W[0][u, iPW] = wpw * sPW["std"]
    net.b[0][u] = wpl * sPL["mean"] + wpw * sPW["mean"] + c


# Setosa step: petal length < 2.5 cm (setosa max 1.7, others min 3.0). Ramp 2.4..2.6, slope 5/cm.
K = 5.0
unit(0, -K, 0, K * 2.6)   # relu(5*(2.6 - PL))
unit(1, -K, 0, K * 2.4)   # relu(5*(2.4 - PL))
net.describe(0, 0, "petal length below 2.6 cm (ramp, 5 per cm)")
net.describe(0, 1, "petal length below 2.4 cm (ramp, 5 per cm); u0-u1 = step 'PL < 2.5'")

# Virginica step: petal length + petal width > 6.55 cm. Soft ramp 6.2..6.9 (classes overlap there).
T, HW = 6.55, 0.35
K2 = 1.0 / (2 * HW)
unit(2, K2, K2, -K2 * (T - HW))  # relu(K2*(s - 6.2))
unit(3, K2, K2, -K2 * (T + HW))  # relu(K2*(s - 6.9))
net.describe(0, 2, "petal size score PL+PW above 6.2 cm (ramp)")
net.describe(0, 3, "petal size score PL+PW above 6.9 cm (ramp); u2-u3 = soft step 'PL+PW > 6.55'")

A = 5.0
# setosa logit = A * step(PL<2.5)
net.W[1][0, 0], net.W[1][0, 1] = A, -A
# versicolor: constant default
net.b[1][1] = A / 2
# virginica logit = A * step(PL+PW > 6.55)
net.W[1][2, 2], net.W[1][2, 3] = A, -A

net.save()
