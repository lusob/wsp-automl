# Banknote circuit (4 -> 4 -> 3 -> 2, relu, all weights hand-set)

**Idea.** Genuine notes have a higher wavelet *variance*. When variance is about the same, genuine notes also have higher *skewness* and
*curtosis*. One hand-chosen linear score captures most of this. A small rule handles one forged cluster that the score misses.

**Layer 1**
- u0 = relu(S), u1 = relu(−S), where S = 0.5·(7.9·variance + 4.2·skewness + 5.3·curtosis + 0.6·entropy − 7.3)
  in raw units. S is the "genuineness" score, split into positive evidence (genuine) and negative evidence (forged).
- u2 = relu(−3 − curtosis): how far curtosis drops below −3.
- u3 = relu(skewness − 6): how far skewness rises above 6.

**Layer 2**
- v0 = u0 and v1 = u1: pass-throughs.
- v2 = relu(u2 − 3·u3), the "flat-arm forgery" detector: curtosis < −3 AND skewness not above 6. In train, all 43 notes
  with curtosis < −3 and skewness ≤ 6 are forged. All 62 with skewness ≥ 7 are genuine (high skewness vetoes the detector).
  Some notes in this forged arm have variance up to about 2.4, where S alone wrongly says genuine.

**Read-out:** logit_genuine = v0; logit_forged = v1 + 2·v2. The logit difference is S, less the arm penalty. Typical
margins are ±5–10, and near-boundary notes stay close to 50/50.

Results: try 1 (score only) had 99.2% validation accuracy. Try 2 added the arm detector and reached 100%, log loss 0.017.
