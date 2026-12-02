# Circuit: hand-set credit scorecard (58 → 14 relu → 2)

The model is a points-based credit scorecard. Each of the 14 hidden units is a non-negative "evidence" unit. Good-evidence units add 1:1 to the `good` logit and bad-evidence units add 1:1 to the `bad` logit. The `good` bias is +1.2: it carries the roughly 69% good prior and offsets the risk that is nearly always present (instalment rate, duration).

- **u0 / u1 checking account** (strongest signal). No account +1.2 good and ≥200 DM +0.6 good; overdrawn (<0) +0.7 bad and 0–200 DM +0.3 bad.
- **u2 / u3 credit history.** "Critical/other existing credits" (an established borrower) +0.7 good. Delayed (+0.5), no credits/all paid (+0.6) and all paid at this bank (+0.8) count as bad.
- **u4 / u5 purpose.** Used car, radio/TV, retraining and domestic appliance count as good. New car, education, repairs and furniture count as mildly bad.
- **u6 / u7 savings.** ≥1000 DM (+0.7), 500–1000 (+0.5), unknown (+0.3) and 100–500 (+0.1) count as good; <100 DM +0.25 bad.
- **u8 duration hinge.** Adds 0.03 bad per month above 12 months.
- **u9 amount hinge.** Adds 0.1 bad per 1000 DM above 4000 DM.
- **u10 instalment hinge.** Adds 0.2 bad per step of instalment rate above 1.
- **u11 youth hinge.** Adds 0.04 bad per year below age 30.
- **u12 stability (good).** Real estate, own home, guarantor, non-foreign worker, 4–7 or ≥7 years in the job, male single, telephone.
- **u13 instability (bad).** No known property, instalments at another bank, free housing, under 1 year in the job or unemployed.

Decision: predict `good` when the summed good points plus 1.2 exceed the summed bad points. Typical margins are 0.5–3 logits.
All weights come from domain knowledge (the classic German-credit risk directions), adjusted slightly using the train class shares. Nothing was fitted.
Result: in-sample accuracy is 0.906 (29/32) against a 0.688 majority baseline, with log loss 0.35.
