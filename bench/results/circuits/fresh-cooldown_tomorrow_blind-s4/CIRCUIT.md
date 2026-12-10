# Circuit: "moderately low f9" band detector (14 -> 4 relu -> 2)

Exploration: c0 (5/32 rows) is not separated by any single feature except f9. Four of the five c0 rows
have f9 between 39.5 and 42.2. Only one c1 row falls in that range. The very lowest f9 values (35.8, 39.1) are c1.

Layer 1 (all four units look only at f9; the edges are steep, 1 per 0.1 std):
- u0: ramp "f9 below 42.35"; u1: the same ramp minus 1. u0 − u1 = a clipped 0/1 step "f9 < ~42.2".
- u2: ramp "f9 below 39.35"; u3: the same ramp minus 1. u2 − u3 = a clipped 0/1 step "f9 < ~39.1".
- band = (u0 − u1) − (u2 − u3) = 1 exactly when 39.35 < f9 < 42.35, and 0 otherwise.

Read-out: logit(c1) = 0; logit(c0) = −3.0 + 4.4·band.
- Outside the band, c0 is rare (1 of 27 rows), so it leans c1 at about 95%.
- Inside the band, c0 wins at about 80% (4 of 5 rows there are c0).

Result (try 1, in-sample): accuracy 0.9375 vs a 0.844 majority baseline, log loss 0.22.
Errors: one c0 row with ordinary f9 (43.4) and one c1 row inside the band (f9 40.6). I left both alone
on purpose, because fitting them would mean memorising rows. Caveat: the lower edge of the band rests on just 2 rows,
so it is the least trustworthy part of the rule.
