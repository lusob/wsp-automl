# Circuit: clipped f10 score + small f2/f4 corrections (12 -> 6 relu -> 2)

The model computes one score d = logit(c1) − logit(c0) and splits it ±d/2 across the two logits.

**Main signal: f10** (it separates the classes best: every train row with f10 < 7.7 is c0, almost every row with f10 > 8.4 is c1).
- u0 = relu(f10 − 6.5), u1 = relu(f10 − 9.0), both in raw units. Together, u0 − u1 is f10 clipped to [6.5, 9.0], so the
  large low outliers (f10 ≈ −5) can't dominate.
- Contribution: 2.5 · (clipped f10 − 7.95). The decision point 7.95 sits in the gap between the classes. The contribution
  runs from about −3.6 (sure c0) to +2.6 (sure c1).

**Secondary evidence**, linear pass-throughs as relu pairs in z units:
- u2/u3 = f2 above/below its mean. High f2 points to c0 (weight −0.4 per std).
- u4/u5 = f4 above/below its mean. High f4 points to c1 (weight +0.3 per std).
These only matter near the f10 boundary, where they act as tie-breakers.

Left out on purpose: f5 duplicates f10 (r = 0.98). f6, f8 and f9 carry weaker signals in the same direction, and adding
them didn't fix the borderline rows without fitting individual rows.

Result (in-sample, try 2): accuracy 30/32 = 0.9375, log loss 0.17. The two remaining errors have f10 in the 7.7–8.3
overlap zone, and their other features point the wrong way.
