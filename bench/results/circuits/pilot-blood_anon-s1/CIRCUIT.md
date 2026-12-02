# Circuit: "recent, frequent donor" detector

Data reads like blood-donation records: f1 = months since last donation, f2 = number of donations,
f3 = 250·f2 (redundant, unused), f4 = months since first donation. Minority class c0 = an active donor.

Layer 1 (relu, 4 units = two clipped steps):
- u0 − u1: step "recent": 1 if last donation ≤ 4.5 months ago, 0 if ≥ 5.5 (relu(5.5−f1) − relu(4.5−f1)).
- u2 − u3: step "high donation rate": a linear version of f2/f4 ≥ ~0.2 donations per month:
  g = (f2 − 0.2·f4 + 0.4)/1.6 + 0.5, clipped to [0,1] (1 when f2 − 0.2·f4 ≥ 0.4, 0 when ≤ −1.2).

Layer 2 (1 unit): AND = relu(recent + high_rate − 1).

Read-out: logit(c0) − logit(c1) = −2.3 + 3.0·AND.
- Outside the rule, c0 is rare (2/23 in train), so the model says c1 with p ≈ 0.91.
- Inside the rule, c0 is 6/9, so the model says c0 with p ≈ 0.67. These are modest, calibrated confidences.

Result (try 1, in-sample): accuracy 0.844 (27/32) vs. 0.75 majority; log loss 0.387.
Remaining errors: one copy of the duplicated row (2,1,250,2), which appears with both labels;
a borderline new donor (4,1,250,4); a frequent recent donor labelled c1 (4,14,3500,40); and two long-lapsed
donors labelled c0 (f1 = 21, 26). Fixing those would mean fitting single rows, so they were left alone.
