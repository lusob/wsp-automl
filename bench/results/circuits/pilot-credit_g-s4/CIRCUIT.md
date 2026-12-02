# Circuit: hand-written credit scorecard (55 -> 2 relu -> 2)

The model is one bank-style **bad-risk scorecard**: a linear sum of points, where positive means riskier.
- **Checking account** (strongest): no checking account −1.6, overdrawn (<0) +0.9, 0–200 +0.8, ≥200 0.
- **Instalment plans at another bank** +1.2 (the applicant is already stretched).
- **Credit history**: "all paid" +1.0; critical/other credits −0.2; no credits −0.3.
- **Purpose**: education +1.0, new car +0.3, used car −0.2, radio/tv −0.1.
- **Savings**: <100 +0.3, 100–500 −0.5, none known −0.2.
- **Employment**: unemployed +0.6, <1 yr +0.4, 1–4 yrs −0.5, ≥7 yrs +0.3.
- **Property**: none known +0.5, car −0.2. **Third parties**: guarantor needed +0.7, co-applicant +0.2.
- **Married/widowed male** −0.4. **Duration**: +0.3 per std (~15 months) longer.

Hidden layer:
- `u0 = relu(score)` is the positive part (how risky the applicant is).
- `u1 = relu(−score)` is the negative part (how clearly safe the applicant is).

Read-out: `logit_bad − logit_good = 1.5·(u0 − u1) − 0.8`. The −0.8 is the class prior log(10/22), since good is
the majority class. Each logit gets half of this, with opposite signs. The applicant is predicted bad when the
score is above about 0.53.

Result (in-sample, try 2): 87.5% accuracy. All 10 bad rows are caught and 4 good rows are flagged as bad.
Those 4 are unusual applicants (for example: overdrawn, unemployed, with a co-applicant, yet good), and I left them alone rather than over-fit.
