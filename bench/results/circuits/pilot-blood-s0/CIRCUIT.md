# Circuit: "an active, regular donor comes back"

Network: 4 → 3 → 1 → 2, sigmoid. Every weight was set by hand in build.py.

**Layer 1: three soft-step detectors (about 3 logits per raw unit, so near-binary)**
- u0 RECENT: recency_months ≤ ~5 (they gave blood in the last few months).
- u1 REPEAT: frequency_donations ≥ 6 (an established repeat donor, not a one-off).
- u2 STEADY: frequency − 0.14·months_since_first > 0.15, i.e. at least about one donation per 7 months of tenure.
  This rejects long-time donors whose rate has slowed (e.g. 7 donations over 52–62 months, 6 over 75 months).

**Layer 2: AND**
- ACTIVE REGULAR = sigmoid(6·(u0+u1+u2) − 15). It fires only when all three detectors are on.

**Read-out**
- logit(donated) = 4.5·AND − 2.2; logit(no_donation) = 0.
  When the AND is off, the −2.2 bias gives about 10% donated (close to the base rate outside the active-regular group).
  When it is on, the logit is about +2, i.e. 85–90% donated.
- monetary_cc_blood is ignored because it is exactly 250 × frequency.

**Result (in-sample):** 30/32 correct (accuracy 0.9375, log loss 0.255), against a majority baseline of 0.75.
Missed: two brand-new recent donors with 1–2 donations. One of them, (2, 1, 2), has exactly the same
features as a non-donor, so I left them out rather than overfit.
