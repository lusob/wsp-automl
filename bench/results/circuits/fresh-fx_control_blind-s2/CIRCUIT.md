# Circuit (try 2: one hidden layer, 10 ReLU units)

The model adds up log-odds evidence for c1, split symmetrically over the two logits. There are no interactions.

- **Prior (-0.2):** an average row with f4 in its middle band leans slightly to c0.
- **u0/u1, f1 (linear, +0.9 per std):** the main signal; higher f1 means c1.
- **u2/u3, f3 (linear, -0.25 per std):** higher f3 leans weakly to c0.
- **u4/u5, f3 high (-0.9):** ramps in from 46.6 to 47.4, then stays flat.
- **u6/u7, f4 very low (+1.8):** ramps in from -42.8 down to -43.4, then stays flat. All 6 training rows below -43 are c1.
- **u8/u9, f4 above the middle band (+0.8):** ramps in from -40.6 to -40.0, then stays flat.
- **f2, f5, f6:** unused; their class means barely differ.

**Reliability.** In-sample accuracy is 26/32 (0.81), log loss 0.49, against a majority baseline of 0.53.
The thresholds were chosen by looking at the same 32 rows, so expect lower accuracy on new data.
The f4 shape is the least certain part: it was added after try 1 (linear f4, 0.66) and rests on few rows.
The features are anonymous, so no domain knowledge supports these rules.
Known misses: two of the three rows at f1=9.83 are c1, against the f1 trend; left unfixed to avoid memorising rows.
