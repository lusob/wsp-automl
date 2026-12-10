# Circuit: a soft box around c0 (8 -> 7 -> 1 -> 2, relu)

The model predicts c1 unless a row falls in or very near one compact region where the c0 training rows sit.

- **Layer 0, u0-u1:** penalty when f1 is below 12.2 or above 14.5.
- **Layer 0, u2-u3:** penalty when f2 is below 17.8 or above 18.3.
- **Layer 0, u4:** penalty when f5 is below 19.2.
- **Layer 0, u5:** penalty when f6 is above 23.75.
- **Layer 0, u6:** weak penalty when f8 is below -5.3 (3 of 4 c0 rows have high f8, one does not).
- **Layer 1, u0:** soft AND. Starts at 4.7 and subtracts all penalties, stopping at 0.
- **Read-out:** c0-vs-c1 log-odds = -3.5 + u0, so p(c0) is about 0.77 inside the box and 0.03 far away.

f3, f4 and f7 are unused: they showed no clear c0 pattern.

**Evidence and limits.** One try used: in-sample accuracy 31/32 (majority baseline 28/32), log loss 0.110.
Thresholds were chosen by looking at these same 32 rows, with only 4 c0 examples, so the score is optimistic
and the box edges are uncertain. The one miss is a c1 row nearly identical to a c0 row; it was left wrong
on purpose rather than adding a rule for a single row.
