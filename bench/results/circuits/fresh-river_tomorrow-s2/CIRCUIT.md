# Circuit: river-rise scorecard (10 → 10 sigmoid → 2)

Each hidden unit is a soft yes/no step (0..1). The read-out adds its hand-set log-odds for `rising`,
split symmetrically (+w/2, −w/2) over the two logits. Bias −2.5: a dry, steady river rarely rises.

- **Momentum** – u0: 1d change > ~3% (+1.8); u1: 1d change > ~30% (+0.6); u2: 1d change < ~−3%, recession (−1.0).
- **Rain tomorrow** – u3: > ~2.5 mm (+1.5); u4: > ~10 mm (+1.0 more).
- **Rain today** (runoff lag) – u5: > ~4 mm (+1.2); u6: > ~15 mm (+1.2 more).
- **Wet catchment** – u7: > ~10 mm over the last 3 days (+0.7).
- **Very large river** – u8: discharge > ~1500 m3/s, relative changes are small (−0.7).
- **Spent flood wave** – u9: 3d change exceeds 1d change by > ~35 points, so the rise came earlier (−2.5).

In practice `rising` needs about two agreeing signals (e.g. already rising + rain tomorrow), and a spent
flood wave cancels one or two of them. Latitude, month, temperature and 7-day rain are not used.

Result (try 2 of 10 used): 28/32 correct (0.875), log loss 0.317, against a majority baseline of 0.75.
This is **in-sample**: thresholds and weights were chosen after looking at these same 32 rows, and u9 was
added after seeing try 1's errors, so expect lower accuracy on new data.
Known misses: three rivers with rain and/or momentum that did not rise, and one flat, nearly dry one that did.
They were left alone because fixing them would mean memorising rows.
