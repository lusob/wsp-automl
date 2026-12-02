# Circuit: "recently active AND recently recruited" → donated

Architecture: 4 → 2 → 1 → 2, sigmoid, 17 hand-set parameters.

**Layer 1: two step detectors (sigmoid, slope 8 per std)**
- u0 *recent donor*: on when months since last donation ≤ ~5.5. All 8 training donors gave blood within the last 4 months.
- u1 *recent starter*: on when months since first donation ≤ ~31.5. Long-tenure donors who still give only rarely tend not to come back.

**Layer 2: AND**
- v0 = sigmoid(10·u0 + 10·u1 − 15). It turns on only when both detectors fire.

**Read-out**
- logit(donated) − logit(no_donation) = −3 + 3.4·v0.
- Default: confident "no_donation" (about 95%), matching the low base rate among lapsed or long-tenure donors.
- When the AND fires, the margin is about +0.4: a mild "donated" (about 58%), which matches the ~7/12 donor rate in that group.
- Frequency and monetary value are not used. Monetary value is just 250 × frequency, and neither separated the classes once recency was known.

Result (in-sample, try 1): accuracy 0.844 (trivial baseline 0.75), log loss 0.374.
Errors: one long-tenure donor (41 months since first donation), and four recent, low-count donors who didn't return. They look like noise, so I didn't add rules for them.
