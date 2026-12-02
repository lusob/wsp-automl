# Circuit: "recent, dense, regular donor" (4 → 5 → 3 → 2, sigmoid)

**Rule:** a donor counts as a returner if they gave in the last 6 months, have given at least 5 times,
and have averaged at least one donation per 5 months over their career. Everyone else is predicted
"no_donation". How long ago they last gave changes how confident that prediction is.

**Layer 1 (near-step sigmoid detectors, slope 3 per raw unit, thresholds on half-steps):**
- u0 recent: recency ≤ 6 months
- u1 regular: frequency ≥ 5 donations
- u2 dense: frequency − time_since_first/5 ≥ 0, i.e. at least one donation per 5 months (a linear score on two inputs)
- u3 fairly recent: recency ≤ 9 months
- u4 lapsed: recency > 21 months
(monetary is ignored because it is exactly 250 × frequency.)

**Layer 2:**
- v0 = AND(u0, u1, u2): sigmoid(6·(sum − 2.5)), the "likely returner" gate
- v1, v2: pass the fairly-recent and lapsed detectors through.

**Read-out:** logit[donated] − logit[no_donation] = −1.95 + 1.85·v0 + 0.6·v1 − 0.95·v2. The no_donation logit is 0.
Each cell's value is the shrunk train log-odds for that cell: last gave 10–21 months ago 12% (−1.95); gave within 9 months
but not a dense regular about 21% (−1.35); lapsed more than 21 months 4% (−2.9); gate on 64.5%, n=62 (+0.5, predicts donated).

**Validation (try 3):** accuracy 0.809 (baseline 0.763), log loss 0.455. In try 1, separate step
thresholds on career length scored 0.756, below baseline. The density ratio generalised better and also
catches heavy donors with long careers.
