# Circuit: short-horizon FX mean reversion (6 -> 2 tanh -> 2)

The model bets that the euro's recent move against a currency partly reverses the next business day.

- **Unit 0, 20-day trend** (main vote): tanh of `ret_20d_pct`, centred at 0%. About +1 once the euro has risen
  more than ~1%, about -1 once it has fallen more than ~1%.
- **Unit 1, 5-day move** (minor vote): a gentler tanh of `ret_5d_pct`, centred at 0%. It mostly matters when
  the 20-day trend is close to flat.
- **Read-out**: logit(up) - logit(down) = -1.2 * unit0 - 0.3 * unit1, with no bias (classes are near balanced).
  Both up -> predict `down`; both down -> predict `up`. Probabilities stay within about 18-82%.

Not used: `ret_1d_pct`, `vol_20d_pct`, `weekday_mon0`, `emerging_market`. I saw no effect in 32 rows that I would trust.

Evidence and limits:
- In-sample accuracy is 25/32 (78%) against 53% for the majority class; log loss 0.590. 2 of 10 tries used.
- The direction of the rule and the zero threshold were chosen after looking at these same 32 rows, so 78% is
  optimistic. Next-day FX moves are close to a coin flip; expect much lower accuracy on new data.
- The 7 misses are left alone: 6 go against the reversion rule, 1 is a near-zero move in a very low-volatility
  currency. Patching them would be memorisation.
