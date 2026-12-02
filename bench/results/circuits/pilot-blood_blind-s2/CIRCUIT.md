# Circuit (4 -> 3 -> 2 -> 2, relu)

Default is c1 (75% prior). c0 only shows up when **f2 is at its floor (< 11.1)** *and* **f3 is high for the given f1**.

Layer 1 (detectors)
- u0, u1: steep ramps on "f2 < 11.1". Together u0 − u1 is a clean 0/1 "low f2" step. Every c0 row but one has f2 ≤ 10.86.
- u2: relu(z_f3 − 0.825·z_f1 − 0.25) is how far f3 sits above its f1 trend line (f1 and f3 have r = 0.825).
  c0 rows tend to have more f3 than their f1 would predict.

Layer 2 (gates)
- v0 = relu(2.5·u2 − 5·(1 − low)) is an AND gate: the graded excess-f3 signal, switched off whenever f2 is not low.
- v1 = low-f2 step (0/1).

Read-out: logit(c1) − logit(c0) = 2.5 − 1.9·v1 − v0
- f2 high: margin +2.5, so c1 at about 92%.
- f2 low and f3 normal for its f1: margin +0.6, so c1 at about 65%.
- f2 low and f3 above its f1 trend by more than about 0.49 z: margin turns negative, so c0.
  Further above the trend gives a more confident c0.

Result (in-sample): accuracy 0.844 against a 0.75 baseline, log loss 0.465. The remaining errors sit on the
boundary. One is a c0 row with f2 = 12.65. I left them alone so the model doesn't fit single rows.
