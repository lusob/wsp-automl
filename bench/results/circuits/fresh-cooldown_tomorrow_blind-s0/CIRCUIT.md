# Circuit: c0 = low f1 AND low f2 AND low f12 AND low f13

Network: 14 → 4 → 1 → 2, sigmoid everywhere, all weights set by hand.

**Idea.** All five c0 rows share one profile: they are low on f1, f2, f12 and f13 at the same time. Each of these alone
is a weak signal, because many c1 rows are low on one or two of them. Only one c1 row is low on all four.

**Layer 1: four soft "below threshold" detectors** (sigmoid steps, close to 1 when clearly below):
- u0: f1 < 9.0 (slope 4 per raw unit). c0 max is 8.53.
- u1: f2 < 37.095 (slope 60 per raw unit, because f2 is narrow). c0 max is 37.06; c1 rows start at 37.13.
- u2: f12 < -7.5 (slope 2). c0 max is -8.40; the c1 rows that look like c0 sit near -5.
- u3: f13 < -31.5 (slope 4). c0 max is -31.85.

**Layer 2: AND unit.** h = sigmoid(8 · (u0+u1+u2+u3 − 3.35)). It is about 1 only when all four detectors fire;
if any one fails, the sum drops to about 3 or less and h falls to about 0.1 or below.

**Read-out.** logit(c0) − logit(c1) = 5.1·h − 3.5. When the profile matches this is about +1.6
(p(c0) ≈ 0.83, which is 5 of the 6 matching training rows). Otherwise it is about −3.5 (p(c1) ≈ 0.97).

**Result (in-sample):** 31/32 correct (96.9%), log loss 0.114; majority baseline is 84.4%. The one error is a c1 row
that matches all four conditions. Its only odd value is an extreme f9 (60.75). I left it alone on purpose,
because a rule for that one row would be overfitting.
