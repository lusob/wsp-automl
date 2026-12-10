# Circuit: "c1 unless one of two c0 rules fires" (10 -> 8 -> 2 -> 2, relu)

**Default.** The output biases favour c1 by 2.2 logits (p about 0.90).

**Layer 1: four soft steps, each a pair of relu hinges (ramp minus saturation, 0 to 1)**
- u0-u1: f6 high (0 at -31.84, 1 at -31.70)
- u2-u3: f5 at its usual ceiling (0 at -28.45, 1 at -28.10)
- u4-u5: f4 low (0 at 19.65, 1 at 19.35)
- u6-u7: f5 not extreme (0 at -31, 1 at -30)

**Layer 2: two ANDs, relu(a + b - 1)**
- Rule A: f6 high AND f5 at its ceiling -> c0
- Rule B: f4 low AND f5 not extreme -> c0

**Read-out.** A fully active rule moves the margin by 3.6 towards c0 (p(c0) about 0.80). f1-f3 and f7-f10 are unused.

**Result.** Try 1 of 10: 30/32 correct, log loss 0.26, in-sample; majority baseline 24/32.
**Caveats.** Rules and thresholds were chosen by looking at these same 32 rows, with no domain meaning for the features.
Each rule rests on 3-5 rows, so expect lower accuracy on new data. The f5 conditions exclude only 1 (A) and 2 (B) c1 rows.
The two errors were left alone: one c1 row nearly duplicates a c0 row, and one c0 row (f6 = -31.93) sits among c1 rows.
