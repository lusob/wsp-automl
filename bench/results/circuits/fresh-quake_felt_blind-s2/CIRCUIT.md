# Circuit (8 -> 4 relu -> 2)

The model predicts c1 by default and switches to c0 when f8 is high and nothing vetoes it.
Margin = logit(c0) - logit(c1), split evenly over the two logits. Hinges rise 1 per std.

- Bias -3: c0 is rare (12.5% of train), so no evidence means c1 (p about 0.95).
- u0, f8 above -6 (+7): the main evidence for c0. Alone it flips the decision at f8 of about -5.16.
- u1, f4 above -44 (-5): veto. High-f8 rows with raised f4 are mostly c1.
- u2, f7 below -32 (-2): weaker veto. No c0 training row has f7 this low.
- u3, f1 above 13 (+0.6): mild support for c0, as two of the four c0 rows have high f1.

f2, f3, f5 and f6 are unused.

Caveats: thresholds and weights were set by hand from reading the 32 training rows, including working out
margins for the borderline ones. Accuracy of 1.0 (log loss 0.06, try 1) is in-sample, with only 4 c0 rows.
- The u1 threshold and weight were chosen so that one c1 row (f8=-4.61, f4=-42.57) lands on the right side;
  it does so only narrowly (p=0.56).
- u2 is what keeps one other c1 row (f8=-5.02, f7=-33.11) correct.
- u3 is what keeps one c0 row (f1=24.94) correct, and it is uncapped, so an extreme f1 could outweigh a veto.
