# Circuit (13 -> 4 sigmoid -> 2, try 2: accuracy 0.844, log loss 0.406)

The default answer is **c0**. Either of two rules switches it to **c1**, and a weak linear score adjusts confidence.
The read-out is d = logit(c1) − logit(c0), split symmetrically: +d/2 on c1 and −d/2 on c0.

- **u0: step "f2 below 37.3"** (sigmoid, slope 12/std). Very low f2 is almost always c1 (6/6 below 37.3). Weight +3.5.
- **u1: step "f5 dipped below −16.3"** (slope 10/std). f5 sits at its ceiling (≈ −16) most of the time; a moderate dip
  marks c1 (9/9 rows between −17.8 and −16.4). Weight +3.5.
- **u2: step "f5 below −18.5"** (slope 5/std). Cancels u1 for an extreme dip (−3.5); the only such row is c0.
  Together, u1 − u2 forms a band detector.
- **u3: soft score sigmoid(−z_f2 + 0.8·z_f4 − 0.5·z_f13)**. Low f2, high f4 and low f13 all lean toward c1 (these have
  the largest class-mean gaps). Weight +1.5, centred so that a neutral score adds nothing.
- **Bias** −1.3 when no rule fires: about log(5/18), the c1 rate among rows where neither rule fires.

So the model says "c1 if f2 is very low OR f5 shows a moderate dip, otherwise c0", and the soft score shifts the
probabilities. Errors: 5 c1 rows with ordinary f2 (37.5–38.6) and no f5 dip. Nothing general separates them, so they were
left alone rather than over-fit.
