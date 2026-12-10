# Circuit (try 2: 10 -> 4 relu -> 2)

The margin (c1 logit minus c0 logit) is `5.0 * ramp + 1.0 * evidence - 2.6`; predict c1 when it is positive.

- **u0 - u1: f9 ramp (main rule).** 0 when f9 is above 8.80, rising to 1 at 8.45, then flat. Low f9 means c1.
  It is centred in the empty gap between 8.52 and 8.72 in the training rows. Saturation stops the long low tail dominating.
- **u2 - u3: linear evidence (secondary).** A relu pair passing through a hand-set score on z-scored inputs:
  `0.7*f8 - 0.5*f10 - 0.3*f1 - 0.4*f2 + 0.2*f3`. Signs follow the class means; sizes were chosen by judgement.
  It shifts confidence and decides cases where f9 is near the threshold.
- **Read-out.** The margin is split equally, with opposite signs, over the two logits.
- **Unused:** f4, f5, f6, f7 (weaker or redundant class differences).

In-sample result: 31/32 correct, log loss 0.136. These are the same rows used to choose the thresholds and
weights, so this is optimistic and says little about accuracy on new data.
Known miss: a c0 row with f9 = 8.04, left wrong on purpose rather than adding a rule for one row.
Least certain correct row: f9 = 8.729 with high f8 (p = 0.53); the ramp was steepened after try 1 to fix it.
