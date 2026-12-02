# Circuit: "recent, regular, newish donor" → donated

Net 4 → 3 → 1 → 2, sigmoid. Monetary is ignored (it is exactly 250 × frequency).

**Layer 1: three soft step detectors (each ≈0 or ≈1)**
- u0 **recent**: months since last donation < 6 (slope 2/month; data has a gap between 4 and 8).
- u1 **regular**: 5·frequency − months_since_first + 1 > 0, i.e. roughly one donation per 5 months since the first
  (a linear stand-in for the donation-rate ratio).
- u2 **newish**: first donation < 32 months ago (slope 1/month; gap between 28 and 37). Long-time donors with
  many donations still tended to lapse.

**Layer 2: AND**
- h = sigmoid(10·(u0+u1+u2) − 25): ≈1 only when all three hold.

**Read-out**
- logit(donated) = −2.4 + 3.5·h, logit(no_donation) = 0.
  Outside the profile about 2/24 donated (p≈0.08). Inside it about 6/8 did (p≈0.75).

Result (in-sample): 28/32 = 87.5% vs 75% baseline. Remaining errors are noise: an exact duplicate of a donor row
labelled no_donation, a one-off newcomer, and two long-lapsed donors (recency 21 and 26) who came back.
