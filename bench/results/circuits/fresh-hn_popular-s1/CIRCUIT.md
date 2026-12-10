# Circuit: additive log-odds score (13 -> 12 relu -> 2), try 1

Start at log-odds -1.4 for "popular" and add small bonuses; predict popular if the sum is above 0.

- **u0, u1 quiet hours**: +0.8 for posts up to 08 UTC, fading to 0 at 12 UTC. Strongest pattern in the data (6 of 7 positives).
- **u2 short title**: 0 at 7+ words, rising to +0.3 at 3 words.
- **u3 Show HN** +0.5, **u4 Ask HN** +0.3, **u5 number in title** +0.4.
- **u6 (year)/[pdf] tag** +0.4: prior belief; the only training example is a negative.
- **u7 blog platform** +0.4, **u8 video** -0.7, **u9 github** +0.1: one or two rows each, so mostly prior belief.
- **u10 weekend** +0.1 Saturday, +0.2 Sunday; **u11 question mark outside Ask HN** -0.2: prior belief.

No single bonus reaches "popular"; it takes a combination, e.g. quiet hours + number + very short title.

## Caveats
- All scores are in-sample on 32 rows (7 positive). Weights were chosen after seeing the labels.
- Try 1 scored 27/32 (majority baseline 25/32), but one of those is luck: Show HN + github + quiet hours + 7 or more
  words on a weekday sums to exactly 0, so rounding decides. Two training rows with opposite labels sit there and both
  came out right. Any deliberate tie-break gives 26/32. Treat that combination as a coin flip.
- 5 of 7 popular stories are missed; fixing them would have meant tuning weights to individual rows.
