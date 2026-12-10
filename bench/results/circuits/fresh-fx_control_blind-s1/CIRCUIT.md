# Circuit (try 2; 6 -> 4 sigmoid -> 2)

The model adds up three soft rules as log-odds evidence for `c1`. It starts from -1.0 (leaning `c0`).

- **u0, f1 at its lowest level (< 10.57):** +1.4. In train, 6 of 8 such rows are `c1`.
- **u1, f4 low (< -40.55):** +1.6. In train, 6 of 7 such rows are `c1`.
- **u2 - u3, f2 in the middle band (15.54 to 16.31):** +1.2. Both middle quartiles are 75% `c1`; the outer ones are 38% and 25%.

Any one rule firing is enough to predict `c1`; if none fires the prediction is `c0`. Several rules together only raise
confidence. The evidence is split evenly (+/- half) over the two logits. f3, f5 and f6 are unused: no clear class signal.

**Tries.** Try 1 had the same rules with softer edges (accuracy 0.688). Try 2 sharpened the f4 and f2 edges (0.719,
log loss 0.551; majority baseline 0.531). 8 tries were left unused on purpose.

**Caveats.** The score is in-sample on 32 rows, and the rules and thresholds were picked by looking at those same rows, so
expect lower accuracy on new data, possibly near chance. All rank correlations with the target are weak (|rho| <= 0.16),
and two almost identical rows (f2 = 17.26) have opposite labels. The feature names are anonymous, so the rules come from
descriptive statistics, not domain knowledge; the f2 band is the least certain, since nothing explains its shape.
