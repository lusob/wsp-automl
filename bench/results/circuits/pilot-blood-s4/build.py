"""build.py — hand-written circuit: 'recent donor AND recent starter' -> donated."""
import numpy as np
import lib

net = lib.Net([2, 1], act="sigmoid")

# Layer 0: near-step detectors (sigmoid, steep)
lib.hinge(net, 0, 0, "recency_months", 5.5, scale=8, above=False)
net.describe(0, 0, "recent donor: last donation <= ~5 months ago (step)")
lib.hinge(net, 0, 1, "time_months_since_first", 31.5, scale=8, above=False)
net.describe(0, 1, "recent starter: first donation <= ~31 months ago (step)")

# Layer 1: AND of the two detectors
net.W[1][0] = [10.0, 10.0]
net.b[1][0] = -15.0
net.describe(1, 0, "AND: recent donor and recent starter")

# Read-out: prior strongly favours no_donation; AND flips to a mild 'donated'
# logit(donated) - logit(no_donation) = -3 + 3.4*AND
net.W[2][0, 0] = 1.7
net.b[2][0] = -1.5
net.W[2][1, 0] = -1.7
net.b[2][1] = 1.5
net.save()
