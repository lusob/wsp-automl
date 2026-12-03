# Circuit: points-based rule model (13 -> 22 relu -> 2)

The model sums "points for c1" from hand-chosen detectors; logit(c1) - logit(c0) = total points + bias (-1.35).
Each detector is a clamped 0..1 step built from two relu units, relu(r+.5) - relu(r-.5), with r = (x - thr)/width.

- u0/u1: f1 as a linear relu pair. Lower f1 adds evidence for c1 (-0.7 points per std).
- u2/u3: f13 at its cap (> -17.2) gives -1.2 (9 of 10 capped rows are c0).
- u4/u5, u6/u7: f7 is U-shaped. Very low (< -40.3) or high (> -38.9) values give +1.2 each.
  Rows in the middle band are almost all c0.
- u8/u9, u10/u11: f12 above -5.3 gives +1.0, and above -3.7 adds another +0.7 (5/5 of those are c1).
- u12/u13: low f2 (< 36.8) gives +1.0.
- u14/u15, u16/u17: f10 high (> 52.5) gives +0.7, and f10 low (< 49.8) gives -0.7.
- u18/u19, u20/u21: f4 high (> -21.6) gives +0.6, and f4 low (< -26.4) gives -0.8.

Read-out: logit c1 = +½·(points+bias) and logit c0 = −½·(points+bias). Typical differences fall between -4 and +5.
Thresholds come from sorted value/label listings (gaps between classes), not from fitting.
In-sample: 96.9% accuracy, log loss 0.235 (try 2). The data has only 32 rows, so expect lower accuracy on new data.
