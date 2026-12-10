# Circuit

One hidden layer, 4 relu units. They form two relu pairs, so the model is effectively **linear** in the z-scored inputs.

- **Main score** (u0 = positive part, u1 = negative part): `1.2*f9 + 1.0*f1 + 0.8*f10`.
  These features separate the classes best; all three are high for c0 and low for c1.
- **Supporting score** (u2 = positive part, u3 = negative part): `0.4*f2 - 0.4*f8 + 0.3*f7 - 0.2*f3`.
  Weaker cues that mostly matter when the main score is near zero.
- **Read-out**: `logit(c0) - logit(c1) = 1.8 * (main + support + 0.3)`, split evenly over the two logits.
  Positive means c0.
- f4, f5 and f6 are not used.

How the numbers were chosen: signs and rough sizes come from the class means and from reading the 32 training rows.
The +0.3 bias was set after working out the score by hand for about ten rows, mostly borderline ones. No fitting was run.

Result: 1 of 10 tries used; accuracy 32/32, log loss 0.042. This is **in-sample**: the same rows were used to choose the
weights, so it does not estimate accuracy on new data. The least certain row is a c0 with p = 0.67 (f8 = -33.56, f9 = 8.87).
