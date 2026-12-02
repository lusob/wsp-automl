# Blood-donor return circuit (4 -> 6 relu -> 2)

Idea: a donor comes back in March 2007 if they gave **recently** AND have been giving at a **brisk pace**.
Pace score P = donations − 0.22 × months-since-first-donation. That is, how far ahead they are of roughly
one donation every 4.5 months. The model predicts "donated" only when P > 0.7 and recency ≤ 2–3 months.
Monetary is ignored because it is exactly 250 × frequency.

Hidden units (all raw-unit hinges):
- u0, u1: **recent AND brisk** bonus = relu(3(P−0.7) − 3(recency−2)). u1 is the same unit with margin 1.3,
  so u0−u1 is a ramp capped at +1.8. Each month since the last donation beyond 2 subtracts 3, so lapsed donors
  get no bonus.
- u2, u3: **slow-donor** deficit = clip(0.7 − P, 0, 1). It counts against donating, at most −1.
- u4, u5: **lapsed** step = clip(recency − 2.5, 0, 1). It is ≈ 1 when the last donation was 4 or more months ago.

Read-out: d = logit(donated) − logit(no_donation) = (u0−u1) − (u2−u3) − 0.8·(u4−u5).
The logits are ±d/2. The caps keep confidence in line with the observed base rates:
recent and brisk ≈ +1.8 (5 of 6 donated), recent but slow ≈ −1 (0 of 6), lapsed ≈ −0.8 to −1.8 (3 of 19).

Result (in-sample, best try 4): accuracy 0.875 (majority baseline 0.75), log loss 0.437.
Remaining errors are three lapsed or slow donors who returned anyway, and one recent donor (9 donations in 36 months)
just over the pace margin. I left them, because fixing them would mean fitting individual rows.
