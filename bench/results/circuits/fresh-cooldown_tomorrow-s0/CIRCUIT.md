# Circuit: hand-written cold-front detector (14 -> 3 relu -> 2)

**u0: cold-front risk score.** A linear score in z units (per std) that adds up the signs of an approaching front:
- falling pressure over 24 h (-0.8) and low absolute pressure (-0.5): the trough ahead of the front
- today's rise in max temperature (+0.8): the warm sector just before the front passes
- cloud cover (+0.8) and little sunshine (-0.3): frontal cloud
- max wind (+1.0): the tighter pressure gradient around a front
- month (+0.6): fronts get stronger later in autumn
The relu with bias -1.5 keeps the unit at 0 on ordinary days, and it ramps up above that.

**u1, u2: tropics gate.** Two latitude hinges, relu(a) - relu(a-1), make a clipped step that is 1 at |lat| < 10,
0 at |lat| > 15 and linear in between. Cold fronts rarely reach the deep tropics.

**Read-out:** logit(cooler) - logit(not) = -2.5 + 2*u0 - 3*tropics. With no risk this gives p(cooler) ≈ 8%, close to
the 16% prior and leaning "not". The prediction flips to "cooler" when the raw score passes about 2.75, and
the tropics gate subtracts 3 logits near the equator.

**Result (in-sample):** 31/32 = 96.9% (baseline 84.4%), log loss 0.18. Detected: Moscow with a pressure drop,
Seattle with heavy rain and 30 km/h wind, Sydney's hot pre-change day (+7.4 C), and a subtropical rainy front.
Missed: a Moscow day with steady pressure and no warm jump, which none of the front signals catch.
The closest false alarms (Auckland in winter, Cape Town on a windy day) are kept below threshold by high pressure and strong sun.
