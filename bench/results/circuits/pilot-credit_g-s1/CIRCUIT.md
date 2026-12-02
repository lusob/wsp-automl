# Circuit: hand-written credit scorecard (59 -> 7 relu -> 2)

Logit(bad) is fixed at 0; logit(good) = S + risk-flag adjustments, so the margin is a log-odds of "good".

**Units 0/1 — scorecard S (relu pair, read out as +u0 − u1 = S).** A linear expert score, positive = good risk:
- bias +0.8 (prior odds ~70% good)
- checking: no account +1.2, 0–200 −0.4, <0 −1.3
- history: critical/other credits +0.5 (classic German-credit pattern), no credits / all paid −0.6
- purpose: used car +0.6, radio/tv +0.2, new car −0.3, repairs −0.4, education −0.5
- savings: <100 −0.4, unknown +0.6, ≥500 +0.4
- employment: unemployed −0.5, <1 yr −0.3, ≥7 yrs +0.3
- other plans with a bank −0.6 or a store −0.4; renting −0.4; real-estate property +0.4, no property −0.3
- guarantor +0.5, non-foreign worker +0.4
- duration −0.025/month, amount −0.06 per 1000 DM, instalment rate −0.15/step, age +0.01/year

**Units 2/5 — long-loan step** (ramp above 30 months minus ramp capped at 1, saturating near 41 months): −0.4.
**Units 3/6 — young-applicant step** (age below ~26, saturating at ~22): −0.3.
**Unit 4 — no liquidity buffer**: relu(checking<0 + savings<100 − 1), the AND of both: −0.5.

Result: 81% in-sample accuracy (majority baseline 69%), log loss 0.44. The remaining errors are large
48-month loans that were repaid and two "no checking but bank credit elsewhere" applicants who defaulted.
I left them uncorrected so the model doesn't fit individual rows.
