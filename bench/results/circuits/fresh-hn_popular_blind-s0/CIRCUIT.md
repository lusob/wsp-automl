# Circuit (try 2: 14 -> 3 relu -> 2)

The model starts from c0 and needs evidence to switch to c1.
margin = logit(c1) - logit(c0) = -2.5 + 1.2*u0 + 1.7*u1 + 1.7*u2; predict c1 when it is positive.

- **u0, low f5**: std by which f5 is below -29.93. Alone it flips the prediction only near the lowest f5 seen (-33.8).
- **u1, f3 and f4 jointly low**: -(z_f3 + z_f4) - 1.5, when positive.
- **u2, f3 and f4 jointly high**: (z_f3 + z_f4) - 1.5, when positive. Same weight as u1 by symmetry.
- **Gate on all three**: f7 must be L3. Any other level silences every unit, giving p(c1) of about 0.08.
- **Ignored**: f1, f6, f9 (two values each, too few rare rows) and f2, f8 (constant).

## How far to trust it
- In-sample accuracy is 30/32 (majority baseline 25/32). There is no held-out score.
- Thresholds and weights were set by hand after viewing all 32 labelled rows, so 30/32 is optimistic.
- The f7 gate rests on 8 non-L3 rows, all c0. The f5 trend rests on 7 c1 rows.
- u1 and u2 are the weakest part: added after try 1 to explain its misses, they account for 3 correct rows
  (27/32 without them). With anonymous features, no domain knowledge backs them.
- Two misses left alone: a c1 with f5=-29.93 and a c0 with f5=-33.82, both mid-range in f3/f4.
