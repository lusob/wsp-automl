# Circuit: one hand-set risk score for the rare class c0

Architecture: 14 -> 2 (relu) -> 2. Everything is driven by one linear score in z-units:

    s = -z(f9) + 0.5*z(f1) + 0.5*z(f10)

The c0 rows (5 of 32) have clearly lower f9, and higher f1 and f10, than c1 rows; these were the
three largest class-mean gaps, so a high `s` means "looks like c0".

- **Unit 0** = relu(s - 1.3): how far the score is inside the suspicious zone. It is zero for most rows.
- **Unit 1** = relu(0.5 - s): how clearly the row looks like a typical c1 row.

Read-out: the c1 logit is fixed at 0. The c0 logit = -1.7 (log prior, about 5/27) + 2.5*unit0 - 1.0*unit1.
So a row is called c0 only when s is above about 2.0 (very low f9 together with high f10/f1).
Ordinary rows get p(c0) of about 15% or less, and clearly ordinary rows get less.

Result (in-sample): 90.6% accuracy (baseline 84.4%). It catches 2 of 5 c0 rows with no false alarms.
The other three c0 rows look like typical c1 rows on every feature. I left them alone rather
than over-fit single rows.
