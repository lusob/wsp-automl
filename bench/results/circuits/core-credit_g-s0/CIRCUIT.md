# Circuit: hand-written credit scorecard with checking-gated risk detectors (best: try 7, val acc 0.760)

Architecture: 61 → 8 relu → 2. Bad logit = 0; good logit = 0.85 × (sum below), so a positive score means "good".

- **u0 / u1 – scorecard (relu pair = identity).** A linear log-odds score of "good", with a bias of +0.85 (the prior log(368/157)).
  Hand-set weights: checking account (no checking +0.9, ≥200 +0.4, 0–200 −0.35, <0 −0.6); credit history (critical/other
  credits +0.5, no credits/all paid −1.0, all paid −0.9); purpose (used car +0.6, radio/tv +0.2, new car/furniture/business/
  education −0.25); savings (≥500 +0.6/+0.7, unknown +0.5, <500 −0.25); employment (<1 yr/unemployed −0.25, ≥4 yr +0.15–0.2);
  personal status, guarantor +0.4, real estate +0.3 / no property −0.5, other instalment plans (bank −0.4, stores −0.6),
  housing (own +0.2, rent/free −0.3), foreign worker=no +0.8; duration −0.40 per std, instalment rate −0.12 per std.
- Detectors u2–u7 are **gated on a troubled checking account** (<0 or 0–200). The data show that these risks matter there
  (bad rate 44%) but hardly at all for "no checking"/"≥200" (13%). A −10 input weight from those two levels shuts each gated unit off.
  - **u2 − u6: large loan.** A ramp from 4000 DM that saturates at 8000 DM (u6 cancels u2 beyond 8000). Read-out −0.4 per 2658 DM.
  - **u3 − u4: young applicant.** A clipped step at age < 26 (two steep hinges, difference ∈ [0,1]). Read-out −0.6.
  - **u5 − u7: long loan.** A ramp from 24 months that saturates at 42 months. Read-out −0.5 per 11.6 months, on top of the linear duration term.
- **Temperature 0.85** on the good logit softens over-confident cases (better log loss; argmax unchanged).

Rejected: strengthening the bank/stores plan, rent and no-property weights lowered val acc (0.743).
