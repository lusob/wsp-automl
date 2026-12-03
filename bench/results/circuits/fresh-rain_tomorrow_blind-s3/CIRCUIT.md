# Circuit: one hand-set linear risk score (13 -> 2 relu -> 2)

**Idea.** Five features separate the classes about equally well on their own: f2, f13 and f5 are lower for c1, and f7 and f4 are higher.
f5 is strongly correlated with f13 (r=0.79), and f4 with f2 (r=0.69). Adding f4 or f5 to the score at half weight made the
class ordering worse, so the model uses only the three most separating, least redundant signals, each with equal weight
(in z units):

    S = -z(f2) + z(f7) - z(f13)        (high S means c1: low f2, high f7, low f13)

**Layer 1 (2 relu units, a pass-through pair for S around the threshold T = -0.2):**
- u0 = relu(S - T): how far the row sits on the c1 side of the threshold.
- u1 = relu(T - S): how far the row sits on the c0 side.
T was read off the sorted training scores. It sits at the class boundary, so the class prior is built in and no output bias is needed.

**Read-out:** logit(c1) - logit(c0) = 0.6 * (u0 - u1) = 0.6 * (S - T). Scores range from about -4.3 to +5.1, giving
logit gaps of about 0 to 3. The slope is deliberately gentle because the classes overlap for S between about -2 and +3.

**Result (in-sample, 32 rows):** 81.25% accuracy (baseline 56%), log loss 0.53. 14/18 c0 and 12/14 c1 are correct.
Most errors are c0 rows with low f2 and low f13. No simple, believable rule separated them, so they are left as
errors rather than fitted one by one.
