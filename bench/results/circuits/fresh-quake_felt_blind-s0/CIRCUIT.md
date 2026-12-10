# Circuit (8 -> 5 -> 2 -> 2, relu)

Default answer is `c1` (logit gap -2.5, p about 0.92). Two routes can move it to `c0`.

**Layer 1, distances from the c0 zone (in std units)**
- u0: how far `f1` is below 13.1
- u1: how far `f8` is below -5.4
- u2: how far `f5` is below 18.0
- u3: how far `f7` is above -31.3
- u4: how far `f6` is above 26.6

**Layer 2**
- AND = relu(1 - 2*u0 - 2*u1 - 0.7*u2 - 0.6*u3): high `f1`, high `f8`, `f5` not low; high `f7` only weakens it.
- Alarm = u4: `f6` is unusually high.

**Read-out:** logit(c0) - logit(c1) = -2.5 + 4*AND + 2*Alarm.

**Evidence and limits:** 31/32 in-sample (majority baseline 28/32), one try used. Thresholds were chosen by looking
at these same rows, so this is not a held-out estimate. With 4 `c0` rows, the AND rests on 3 and the Alarm on only 1.
The one miss (`f1`=20.6, true `c1`) was left alone, because fixing it would mean memorising a single row.
