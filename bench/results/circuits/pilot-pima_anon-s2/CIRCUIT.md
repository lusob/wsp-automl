# Circuit: hand-set diabetes-style risk score (8 -> 5 relu -> 2)

The data looks like a metabolic-risk table: f2 ≈ glucose, f6 ≈ BMI, f7 ≈ family-history/pedigree score,
f1 ≈ pregnancies, f8 ≈ age. f3/f4/f5 use 0 as a "missing" code, so the model ignores them.

- **u0 / u1 (relu pair): linear risk score.** In log-odds of c1 per raw unit: +0.035 per glucose point above 120,
  +0.09 per BMI point above 32, +0.9 per pedigree unit above 0.47, +0.12 per pregnancy above 3.8,
  +0.015 per year above 33, then −0.75 as the prior (about 35% positives). u0 carries the positive part
  and u1 the negative part, so u0 − u1 = score.
- **u2 − u4: high-glucose step.** It ramps from 0 to 1 as glucose goes from 165 to about 172, then stays at 1
  (u4 is the same ramp shifted by one unit and acts as a cap). It adds +0.5 logit: very high glucose is
  a strong sign on its own.
- **u3: low-glucose ramp.** Below 105 it adds −0.25 logit per 0.25 std (steep), which pushes clearly normal
  glucose towards c0.
- **Read-out:** logit(c1) − logit(c0) = (u0 − u1) + 0.5·(u2 − u4) − 0.25·u3, split symmetrically ±½ across
  the two logits.

The slopes come from domain knowledge, not fitting. Training (in-sample) accuracy is 71.9% vs a 65.6%
baseline, with log loss 0.508. The remaining errors are borderline scores or older people with high glucose
labelled c0. Those rows go against the expert prior, so I deliberately left them unfixed.
