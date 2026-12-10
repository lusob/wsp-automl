# Circuit (11 -> 3 relu -> 2)

The model computes one evidence score in z units and compares it with a cut:

`score = f9 + 0.5*f4 - f2 - 0.25*f11`, cut = -0.85

- **u0**: how far the score is above the cut. Evidence for c1.
- **u1**: how far the score is below the cut. Evidence for c0.
- **u2**: how far f4 is below 10.4. Extra evidence for c0, because very low f4 goes with c0 even when f2 is low.

Read-out: `logit(c1) - logit(c0) = 1.5*u0 - 1.5*u1 - 1.5*u2`. There is no output bias; the c1 majority is
reflected in the cut being below zero. f1, f3, f5, f6, f7, f8 and f10 are not used.

How the weights were chosen: signs from the class means; sizes, the cut and the f4 threshold by hand after reading
the 32 training rows and working out the score for the borderline ones. No fitting procedure was run.

Result: try 1 of 10, accuracy 31/32, log loss 0.21. This is **in-sample**, on the same rows used to choose the
weights, so expect lower accuracy on new data. The u2 penalty rests on only three c0 rows with f4 < 10.
The one miss is a c1 row (f2=49.54, f4=10.44, f9=8.00) that looks like c0 on every feature with a large weight.
It was left wrong rather than adding a unit for a single row.
