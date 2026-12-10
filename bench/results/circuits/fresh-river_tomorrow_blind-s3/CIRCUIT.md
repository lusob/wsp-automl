# Circuit (10 -> 5 -> 2 -> 2, relu)

Most rows sit on a "normal" plateau (f7 ~ -23.4, f10 ~ 10.16, f1 ~ 44.18) and are mostly c1.
Rows that fall off that plateau tend to be c0. The network measures how far a row has fallen.

**Layer 1 (std units)**
- u0: f7 below -24.5; u1: f10 below 8.0; u2: f1 below 44.15 (deficits, evidence for c0)
- u3 / u4: f1 above 44.20 / above 44.29; their difference is a capped "f1 is high" guard (evidence for c1)

**Layer 2**
- v0: risk = 1.3*u0 + 1.0*u1 + 2.0*u2 - 4*(u3 - u4), floored at 0
- v1: the part of the risk above 4, subtracted so that extreme rows saturate

**Read-out**: logit(c1) - logit(c0) = 1.7 - min(risk, 4). No deficit gives p(c1) ~ 0.85; full risk gives p(c0) ~ 0.91.

**Caveats**: 28/32 correct in-sample (majority baseline 24/32), one try used. Thresholds and weights were chosen
while looking at these same 32 rows, so expect lower accuracy on new data; the f1 guard and the f7/f1 weights
decide a few borderline rows by small margins. The 4 misses are c0 rows on or near the plateau, left unfixed
on purpose. f2-f6, f8 and f9 are unused (zero weights).
