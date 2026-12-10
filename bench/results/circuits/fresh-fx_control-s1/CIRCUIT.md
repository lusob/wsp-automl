# Circuit: three votes on the euro's next-day direction

Network: 6 -> 3 (tanh) -> 2. All weights set by hand; this is try 1.

- **u0, trend**: sign and size of the 20-day return, saturating. Rising euro votes `up` (weight 0.6).
- **u1, last-day move**: sign and size of the 1-day return, saturating. A rise votes `up` (weight 0.4).
- **u2, emerging market**: EM currency votes `down`, developed votes `up` (weight 0.4).

log-odds(up) = 0.6*u0 + 0.4*u1 - 0.4*u2, with no prior. Predict `up` when positive.
Log-odds cannot exceed about 1.3, so probabilities stay near 50%, as suits daily FX.
5-day return, volatility and weekday are unused.

Evidence: 21/32 (65.6%) in-sample against 17/32 for the majority class; log loss 0.631.
The signs and rough weights were chosen after seeing these same rows (class means), so this is not a
held-out estimate. Daily FX is close to a random walk: expect out-of-sample accuracy near 50%.

Tried and dropped (try 2): a 5-day reversal vote (weight -0.3). Same accuracy, log loss 0.634.
Stopped after 2 of 10 tries, because further changes would have fitted individual rows.
