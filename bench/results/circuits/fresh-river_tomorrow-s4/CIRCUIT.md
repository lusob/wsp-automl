# River-rise circuit (10 -> 16 -> 8 -> 2, relu)

**Layer 1** has 8 pairs of hinges. Each pair's difference is a ramp clamped to 0..1:
momentum (1-day change 0 -> 1.5%), falling (1-day change -2 -> -12%), big river (100 -> 500 m3/s),
wet3 (3-day rain 3 -> 10 mm), rain today (1 -> 6 mm), soil (7-day rain 5 -> 20 mm),
storm (3-day rain 10 -> 50 mm), rain tomorrow (1 -> 8 mm).

**Layer 2** combines the ramps. Effect on the log-odds of `rising`, starting from -2.2 (about 10%):
- u0 flow rose today: +1.5
- u1 - u2 rose today AND (big river OR wet last 3 days): +2.0. Large or wet basins keep rising; small dry ones fall back.
- u3 rain today: +1.5
- u4 rain today AND wet soil: +3.0. Dry soil absorbs rain, wet soil sheds it.
- u5 very heavy 3-day rain: +1.0
- u6 rain forecast tomorrow: +1.0 (from domain knowledge; the training class means do not support it)
- u7 steep recession: -0.8

**Read-out**: the log-odds are split evenly over the two logits. Latitude, month, temperature and 3-day change are unused.

**Result**: 31/32 on try 1, in-sample. Thresholds and weights were chosen after reading all 32 rows, so expect
lower accuracy on new data. The miss is a tiny stream that rose with no rain; it was left alone on purpose.
