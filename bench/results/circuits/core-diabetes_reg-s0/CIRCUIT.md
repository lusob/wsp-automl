# Circuit: diabetes progression (10 → 5 relu → 1), best try 5, val R² 0.543

Output = 144 + relu(S) − relu(−S) + 20·u2 + 12·u4. That is a hand-set linear risk score S plus two convex correction ramps.

- **u0 / u1 — linear risk score S, split as relu(S) and relu(−S)** (read out +1 / −1, so S passes through linearly).
  S, in target units per std: bmi +21, s5 (log triglycerides) +23, bp +6, s3 (HDL) −7, sex −8,
  s6 (glucose) +4, s1 (total cholesterol) −6. Obesity and triglycerides dominate. HDL is protective. When s5 is
  fixed, higher cholesterol slightly lowers the prediction (the s5×s1 table showed this).
- **u2 — blood pressure above 100** (ramp, 1 per std, read out ×20): progression is flat in bp up to ~100,
  then rises steeply (the top bp sextile mean is 226 vs ~140 below 100).
- **u3 — bmi below 23 ramp**: this unit is built but its read-out weight is 0, so it has no effect on the output.
- **u4 — obese AND high triglycerides synergy**: relu(z_bmi + z_s5 − 0.8), read out ×12. The target's slope
  against bmi+s5 steepens from ~27 to ~42 per unit above ~0.8, so the prediction gets an extra push when
  both values are high.
- **Bias 144**: the training mean 153.7, minus the average contribution of the always-positive ramps u2 and u4.

Notes: age, s2 and s4 add nothing once the other features are in. Adding s4 made validation worse (try 4).
Most of the remaining errors are patients whose risk profile looks moderate or high but who have very low
progression, or the reverse. That looks like irreducible noise.
