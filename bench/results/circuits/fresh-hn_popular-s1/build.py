"""build.py — hand-written log-odds circuit for 'reached 20 points' on HN."""
import numpy as np
import lib

net = lib.Net([5], act="relu")
W0, b0, W1, b1 = net.W[0], net.b[0], net.W[1], net.b[1]
sp = {f["name"]: f for f in lib.spec["features"]}

# unit 0: Show HN indicator, recovered from its z-score: raw = z*std + mean (0 or 1)
j = lib.feat("is_show_hn")
W0[0, j] = sp["is_show_hn"]["std"]; b0[0] = sp["is_show_hn"]["mean"]
net.describe(0, 0, "Show HN post (0/1)")

# unit 1: blog-platform link (one-hot passthrough)
W0[1, lib.feat("link_kind=blog_platform")] = 1.0
net.describe(0, 1, "link is a blog platform (0/1)")

# unit 2: github link (one-hot passthrough)
W0[2, lib.feat("link_kind=github")] = 1.0
net.describe(0, 2, "link is github (0/1)")

# units 3,4: clipped step "posted at UTC hour <= 10" = relu(11-h) - relu(10-h), in [0,1]
lib.hinge(net, 0, 3, "utc_hour", 11, scale=lib.per_raw("utc_hour", 1), above=False)
lib.hinge(net, 0, 4, "utc_hour", 10, scale=lib.per_raw("utc_hour", 1), above=False)
net.describe(0, 3, "ramp: hours before 11 UTC (positive half of early-hour step)")
net.describe(0, 4, "ramp: hours before 10 UTC (subtracted -> step clipped to 1)")

# read-out: logit_not = 0, logit_popular = additive log-odds score
EARLY = 1.3
W1[1, 0] = 2.4    # Show HN strongly helps
W1[1, 1] = 3.0    # blog platform posts popular
W1[1, 2] = 0.5    # github mildly helps
W1[1, 3] = EARLY  # early (US night / Europe morning) posting helps
W1[1, 4] = -EARLY
b1[1] = -2.0      # late-day, ordinary link: ~12% popular
net.save()
