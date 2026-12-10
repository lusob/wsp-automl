# Circuit: additive log-odds for "story reached 20 points"

Architecture: 13 -> 5 (relu) -> 2. The `not` logit is fixed at 0; the `popular` logit is a hand-set log-odds score.

Layer 1 (detectors):
- u0 **Show HN**: turns the z-scored `is_show_hn` input back into its raw 0/1 value.
- u1 **blog platform link**: passes the one-hot through (0/1).
- u2 **github link**: passes the one-hot through (0/1).
- u3, u4 **early posting hour**: two ramps, relu(11 − hour) and relu(10 − hour). Their difference is a clipped step
  that equals 1 when the post went up at UTC hour ≤ 10 (US night / European morning) and 0 from 11:00 on.

Read-out (popular logit):
- bias −2.0: an ordinary link posted late in the UTC day has about a 12% chance of being popular.
- +1.3·(u3 − u4): posting early raises it to about 33%, which matches the 6 popular out of 18 early posts in train.
- +2.4·Show HN: Show HN posts go over the line (2 of 3 were popular).
- +3.0·blog platform, +0.5·github: author-written links do better than generic sites.
- Title features, Ask HN, weekday: no weight. In this sample they carry little or inconsistent signal.

Result (try 1, in-sample): 84.4% accuracy against the 78.1% majority baseline, log loss 0.42.
The misses are ordinary early-hour posts that turned out popular. That group is truly 1-in-3, so I left it
alone instead of fitting individual rows.
