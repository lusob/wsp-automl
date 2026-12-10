# Circuit: will a Hacker News story reach 20 points?

One hidden layer of 8 ReLU units, read out as an additive log-odds score for `popular`
(split as +half / -half over the two logits). All weights were set by hand.

- **Base +0.5**: a plain external link with a 6-7 word title, posted by 17 UTC, leans popular (p = 0.62).
- **u0 Show HN**: -1.2.
- **u1 Ask HN**: -0.5, on top of the text-post penalty in u2.
- **u2 niche link kind**: video -1.3, blog platform -1.0, github -0.9, arXiv -0.9, text post -0.8.
- **u3 long title**: -0.4 per word beyond 7.5, so 9 or more words tips to `not`.
- **u4 terse title**: -0.6 per word below 6.
- **u5 question mark**: -1.2.
- **u6 (year)/[pdf] tag**: +0.3. This is a domain prior; the single tagged training row was `not`.
- **u7 late posting**: -0.25 per hour after 17 UTC.

In short: predict `popular` only for a plain link with a short, declarative title that is not posted late.
Weekday and "title has a number" are unused: their patterns in 32 rows looked like noise.
Thresholds were chosen by looking at the same 32 rows used for scoring, so the in-sample
accuracy is optimistic. Remaining misses were left alone rather than patched row by row.
