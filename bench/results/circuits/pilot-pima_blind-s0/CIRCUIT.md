# Circuit: hand-set risk score for c1

Architecture: 8 → 8 (relu) → 2. logit_c0 is fixed at 0; logit_c1 is a single hand-written score:

    d = -2.0 · clip(z_f5, -1, +1) + 1.0 · z_f3 − 0.6 · z_f8 − 0.7

- **u0/u1 (f5 above/below mean)**: relu pair passing z_f5 through. Low f5 is the strongest c1 signal
  (the class means differ by about 1 std), weight −2.
- **u6/u7 (f5 beyond ±1 std)**: cancel any f5 effect past 1 std, so very extreme f5 values don't
  make the model overconfident (saturating evidence).
- **u2/u3 (f3 above/below mean)**: pass z_f3 through. High f3 pushes toward c1 (weight +1).
- **u4/u5 (f8 above/below mean)**: pass z_f8 through. Low (more negative) f8 pushes toward c1 (weight −0.6).
- **Bias −0.7**: the class prior (c1 is the minority, log(11/21) ≈ −0.65).

In plain words: predict c1 when f5 is low, especially together with high f3 or low f8. Otherwise predict c0.

Result (in-sample, 32 rows): accuracy 0.844 (trivial baseline 0.656), log loss 0.42. The 5 remaining errors
go against the main trends (e.g. c0 rows with very low f5 and high f1, and a c1 row with the highest f5).
I left them alone rather than fit single rows.
