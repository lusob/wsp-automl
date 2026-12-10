# Circuit: 14 -> 3 (sigmoid) -> 2

The network is a soft AND of three hand-set threshold detectors. When all three fire it predicts c0; otherwise it predicts c1, the 84% majority class.

Layer 1 (sigmoid soft steps, about 5–6 per z-unit):
- u0 = f14 below -18.4. All five c0 rows have f14 < -18.4, while most c1 rows lie above it. This is the main signal.
- u1 = f7 below -39.3. Inside the low-f14 group, this removes c1 rows with relatively high f7 (e.g. -38.5, -39.0).
- u2 = f6 above 13.4, meaning f6 is not at its lowest discrete level (12.53). No c0 row is at that level.

Read-out:
- logit(c0) = 4·(u0+u1+u2) − 10, and logit(c1) = 0.
- If all three detectors fire, the score is about +2, so c0 is predicted (p ≈ 0.88).
- If two fire, the score is about −2, so c1 is predicted (p(c1) ≈ 0.88).
- If one or none fires, c1 is predicted with high confidence.

Result (in-sample, try 1): accuracy 0.969 (baseline 0.844), log loss 0.166. The only error is a c1 row (f14 = -19.06, f7 = -40.2, f6 = 14.26) that meets all three conditions.
