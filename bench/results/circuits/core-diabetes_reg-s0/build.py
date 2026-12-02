"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

f = lib.feat
net = lib.Net([5], act="relu")

# Hand-set risk score (target units per std of each input), domain prior:
# obesity (bmi), triglycerides (s5) and blood pressure drive progression;
# HDL (s3) protective; given the others, sex=2 slightly lower; blood sugar small +.
score = {"bmi": 21.0, "s5": 23.0, "bp": 6.0, "s3": -7.0, "sex": -8.0, "s6": 4.0, "s1": -6.0}
w = np.zeros(lib.N_IN)
for k, v in score.items():
    w[f(k)] = v

# units 0/1: pass the linear score through as relu(+S) and relu(-S)
net.W[0][0] = w
net.W[0][1] = -w
net.describe(0, 0, "linear risk score S (bmi, s5, bp, -s3, -sex, s6), positive part")
net.describe(0, 1, "linear risk score S, negative part")

# unit 2: extra rise of risk when blood pressure above 100
lib.hinge(net, 0, 2, "bp", 100, scale=1.0)
net.describe(0, 2, "bp above 100 (ramp, 1 per std)")
# unit 3: very low bmi floor (below 23 progression flattens out)
lib.hinge(net, 0, 3, "bmi", 23.0, scale=1.0, above=False)
net.describe(0, 3, "bmi below 23 (ramp)")

# unit 4: synergy — obese AND high triglycerides: relu(z_bmi + z_s5 - 0.8)
net.W[0][4, f("bmi")] = 1.0
net.W[0][4, f("s5")] = 1.0
net.b[0][4] = -0.8
net.describe(0, 4, "bmi_z + s5_z above 0.8: obese-and-high-triglyceride synergy")

net.W[1][0] = [1.0, -1.0, 20.0, 0.0, 12.0]
net.b[1][0] = 144.0
net.save()
