"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([5], act="relu")
H = lib.spec["features"][lib.feat("utc_hour")]["std"]  # scale so 1 raw hour = 1 unit

# Hour ramps (1 per raw hour); differences of adjacent ramps give clean 0/1 steps.
lib.hinge(net, 0, 0, "utc_hour", 10, scale=H); net.describe(0, 0, "relu(hour-10)")
lib.hinge(net, 0, 1, "utc_hour", 11, scale=H); net.describe(0, 1, "relu(hour-11)")
lib.hinge(net, 0, 2, "utc_hour", 16, scale=H); net.describe(0, 2, "relu(hour-16)")
lib.hinge(net, 0, 3, "utc_hour", 17, scale=H); net.describe(0, 3, "relu(hour-17)")
# Show HN flag passed through as raw 0/1.
S = lib.spec["features"][lib.feat("is_show_hn")]["std"]
lib.hinge(net, 0, 4, "is_show_hn", 0, scale=S); net.describe(0, 4, "is Show HN (0/1)")

# Read-out: logit_not = 0; logit_popular = prior + 2.4*band(11..16 UTC) - 1.5*showHN
# band = (u0 - u1) - (u2 - u3)  -> 1 for hour 11..16, else 0
prior = np.log(0.16 / 0.84)
band = np.array([1.0, -1.0, -1.0, 1.0, 0.0])
net.W[1][1] = 2.4 * band + np.array([0, 0, 0, 0, -1.5])
net.b[1][1] = prior
net.save()
