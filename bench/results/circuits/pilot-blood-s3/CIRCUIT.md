# Circuit: "active donor" rule (RFM)

Network: 4 -> 3 -> 1 -> 2, sigmoid. One rule: a donor comes back only if they are recent AND frequent AND regular.

**Layer 1 (near-step detectors, slope ~3 logits per raw unit)**
- u0 RECENT: on when the last donation was <= 4 months ago (step at 4.5 months).
- u1 FREQUENT: on when there are >= 4 donations in total (step at 3.5).
- u2 REGULAR: on when donations >= months_since_first / 6, i.e. at least one donation per half-year on average.
  This is a linear score on frequency (+) and time since first donation (−), so long-standing donors with a thin
  history are not counted as active.

**Layer 2**
- v0 ACTIVE DONOR = sigmoid(8·(u0+u1+u2 − 2.5)): a soft AND that fires only when all three detectors are on.

**Read-out**
- logit(donated) = 3.6·v0 − 2.0 and logit(no_donation) = 0. An active donor gets P(donated) ≈ 0.8. Everyone else gets
  ≈ 0.12, close to the no-show base rate.

Result (in-sample, try 1): accuracy 0.906 (trivial baseline 0.75), log loss 0.343, no false positives.
The three misses are donors who did come back despite being lapsed (11 and 16 months) or who had a thin history
(4 donations in 29 months). I left them in rather than bend the rule to fit single rows.
