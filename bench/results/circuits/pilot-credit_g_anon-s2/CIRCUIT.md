# Circuit: hand-set credit scorecard (57 -> 8 relu -> 2)

The data looks like a credit-approval table (c1 = good, c0 = bad). The model is a
linear log-odds scorecard split into four sub-scores. Each sub-score s is one linear
layer-1 unit pair, relu(s) and relu(-s), so the read-out rebuilds s exactly as relu(s) - relu(-s).
Logit gap (c1 - c0) = 0.85 (the prior, about 70% good) + the sum of the four sub-scores, split ±1/2 over the two logits.

- **u0/u1 account**: f1 (likely checking status). L3 +0.8 and L2 +0.6 are good; L0 −0.5 and L1 −0.7 are risky.
- **u2/u3 burden**: loan duration f2, −0.035 per month around 21 months, plus amount f5, −0.06 per 1000
  around 3.9k. Long, large loans push toward bad.
- **u4/u5 history**: credit history f3 (L1 +0.6, L3 −0.2); savings f6 (L0 −0.6, L1/L4 +0.3, L2 −0.1);
  property f12=L2 (probably none) −0.8; other installment plans f14 (L2 −0.6, L0 +0.3);
  housing f15 (L1, probably own, +0.3; L0/L2 −0.5).
- **u6/u7 profile**: age f13, +0.02 per year (young is riskier); personal status f9 (L0 −0.5, L2/L3 +0.3);
  job f17=L3 −0.4; purpose f4 (L3/L9 −0.5, L0 +0.4); f20=L0 (probably not a foreign worker) +0.5; employment f7=L1 +0.3.

The weights are small, domain-style log-odds taken from class shares by level and from common credit-risk
knowledge. No row-specific rules were added. Try 1 scored 90.6% in-sample (7/10 bad and 22/22 good correct;
baseline 68.8%). I didn't chase the remaining 3 misses because that would mean fitting individual rows.
