# Circuit: does an HN story reach 20 points?

One hidden layer of 12 relu units, read out as an additive log-odds score (split symmetrically, ±w/2, over the two logits).
Predict `popular` when the score is above 0.

- **Base**: −1.15 (about 24% popular) for a weekday, daytime link to an ordinary site.
- **u0 weekend ramp**: Sat +0.65, Sun +1.30 (less competition).
- **u1 quiet hours**: +0.30 at 00 UTC, fading to 0 at 06 UTC.
- **u2 (year)/[pdf] tag**: +1.30 (classics and papers do well).
- **u3 Show HN** −0.6, **u4 Ask HN** +0.2, **u5 question mark** −0.3, **u6 number** −0.1.
- **u7–u11 link kind**, relative to `other_site` = 0: big_news −0.4, github −0.4, text_post −0.4, blog_platform −0.5, video −0.9.
- Title length is unused: the class means are almost equal.

In practice `popular` is predicted only for Sunday posts or tagged titles on ordinary sites, plus a few combinations of bonuses.

**Where the weights come from**: the base rate and the size of the Sunday effect were set after looking at the 32 training rows
(3 of 4 Sunday posts were popular). The tag and Ask HN weights are pure domain priors, as neither occurs in train. The rest are
priors whose direction agrees with a handful of rows.

**Result**: 1 of 10 tries used; in-sample accuracy 27/32 = 0.844 (majority 0.781), log loss 0.445. That is a gain of two rows on the
data used to choose the weights, so it is weak evidence of generalisation. The four missed popular stories are weekday posts.
