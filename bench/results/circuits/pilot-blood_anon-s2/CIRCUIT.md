# Circuit: "recent and regular" detector (4 → 2 relu → 2)

How I read the data: it looks like donor/visit records. f1 is months since the last visit, f2 is the number of
visits, f3 is always 250·f2 (redundant, so it gets no weight) and f4 is months since the first visit.
The minority class c0 is people who came recently and keep coming at a good pace.

**Score** (raw units): d = 1.5 · [ (f2 − 0.24·f4) − (f1 − 2) − 0.2 ]
- `f2 − 0.24·f4` counts visits above a pace of about one visit every 4 months.
- `f1 − 2`: each month since the last visit beyond 2 cancels out one surplus visit.
- If d > 0, predict c0 ("last visit ≤ ~2 months ago and on pace"). Lapsed or irregular people predict c1.

**Units**
- u0 = relu(d + 1.8): the commitment score with a floor at −1.8. u1 = relu(d − 3): the part above +3 (the cap).
- Read-out: logit(c0) = u0 − u1 − 1.8 = clip(d, −1.8, 3), and logit(c1) = 0. The floor gives p(c0) ≈ 14% for
  clearly low-score people (about their real c0 share), so very lapsed people don't get overconfident calls.

**Result** (in-sample): 87.5% accuracy against a 75% majority baseline, log loss 0.405. The 3 missed c0 rows are
irregular or lapsed attenders (e.g. one visit 11 months ago). No sensible rule picks them out, so they get
the floor probability. Weights were set by hand, using only descriptive looks at the data.
