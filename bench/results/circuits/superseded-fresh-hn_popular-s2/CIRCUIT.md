# Circuit: additive log-odds score for "reaches 20 points"

One ReLU layer, 13 of 16 units used. Each unit adds to log-odds(popular), split evenly (+/-) over the two logits.
The base is -1.7: an ordinary link, posted on a weekday night, not a Show HN.

- **u0-u4, flags:** Show HN -1.3, Ask HN +0.1, (year)/[pdf] tag +0.9, number in title +0.3, question mark -0.3.
- **u5-u7, link kind:** video -0.6, big news +0.2, github that is not a Show HN +0.3 (an AND-NOT unit). Others 0.
- **u8-u10, UTC hour:** 0 until 05, rises to +1.0 at 10, flat to 19, then -0.08 per hour.
- **u11-u12, weekend:** +0.25 on Saturday and Sunday.
- **Unused:** title length (no clear pattern in 32 rows); u13-u15 are zero.

**Decisions:** "popular" is mainly predicted for (year)/[pdf]-tagged stories posted in the daytime, or when several
smaller positives stack up. Everything else is "not", with probabilities that still rank stories by the score.

**Where the weights come from:** Show HN (0/7 popular) and night hours (0/10 for 00-05 UTC) agree with the training rows.
Ask HN and the year/pdf tag never occur in training, so those weights are domain priors only. The others rest on
very few rows and are mostly prior too.

**Result (try 1 of 10, in-sample):** accuracy 0.781, equal to the majority baseline: it predicts "not" for all 32 rows.
Log loss is 0.426. No further tries were used, since the remaining misses could only be fixed by fitting single rows.
