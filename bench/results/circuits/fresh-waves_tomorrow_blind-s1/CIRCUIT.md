# Circuit

One hidden layer, 10 relu units. They form five pairs `relu(s)`, `relu(-s)`, so the model is in effect a
hand-set linear score. All inputs are z-scores. Positive score means c1, negative means c0.

`logit(c1) - logit(c0) = 2.4*A + 1.5*B + 0.3*C + 0.4*D + 0.2*E + 1.86`

- **u0/u1: A = (f10 - f2)/2.** Main signal. High f10 with low f2 points to c1. The two columns are near mirror images, so they are averaged.
- **u2/u3: B = (f4 + f9)/2.** Second signal, nearly independent of A within each class. High values point to c1.
- **u4/u5: C = f5.** Higher points to c1. Small weight because it mostly repeats A.
- **u6/u7: D = -f11.** High f11 points weakly to c0.
- **u8/u9: E = f7.** Higher points very weakly to c1. This is the least well supported term.
- **Bias.** Puts the boundary midway between the class means, then adds about 0.75 for the c1 majority (22 vs 10).

Slopes for A and B come from class-mean gap / within-class variance; C, D and E are small judgement calls.
f1, f3, f6 and f8 are unused (redundant or weak).

Result (try 2 of 10): 30/32 correct, log loss 0.216. This is **in-sample**: the same 32 rows guided the design, so expect
lower accuracy on new data. D and E were added after seeing try 1 (29/32), and the gain is a single row.
The two misses have A pointing firmly to the wrong class; they were left alone rather than memorised.
