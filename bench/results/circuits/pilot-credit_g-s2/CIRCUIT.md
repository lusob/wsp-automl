# Circuit: hand-written credit-risk scorecard (57 -> 6 relu -> 2)

The network computes one number, risk = logit_bad − logit_good. It adds up six hidden units, scales the sum by 1.3,
and subtracts a prior bias of log(22/10) ≈ 0.79 that favours `good`.

- **u0 / u1, a categorical scorecard as a relu pair.** u0 adds risk and u1 subtracts it, so together they pass the score
  through linearly. Points, where positive means riskier: checking <0 +1.0, 0–200 +0.5, none or ≥200 −0.9;
  history "critical" −0.8; savings <500 +0.3/+0.4, ≥500 or unknown −0.3 to −0.6; employed <1 yr or unemployed +0.4/+0.3,
  4–7 yrs −0.6; purpose furniture +0.4, used car +0.3, business −0.6, radio/tv −0.3; female div/dep/mar +0.5,
  male mar/wid −0.6; no known property +1.0; renting or living for free +0.7; store instalment plans +0.5;
  unskilled resident job +0.4; guarantor −0.4; foreign worker "no" −0.3.
- **u2, long duration:** a ramp above 24 months (+0.8 risk per ~11 extra months).
- **u3, large amount:** a ramp above 7000 DM (+0.5 risk per ~3400 DM).
- **u4, young applicant:** a ramp below age 27 (+1.5 risk per 13 years younger).
- **u5, mature applicant:** a ramp above age 45 (−0.5 risk per 13 years older).

The model predicts `bad` when risk > 0. In-sample: 93.75% accuracy (baseline 68.8%). The two errors are atypical `good`
rows: a 14k DM, 39-month loan with an overdrawn account, and an unemployed 65-year-old on a 42-month loan. I left them as
errors on purpose rather than bend general rules to fit them.
