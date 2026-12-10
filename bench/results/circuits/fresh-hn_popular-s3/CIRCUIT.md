# Circuit (try 2; 12 -> 6 -> 2 -> 2, relu)

logit(popular) - logit(not) = -1.4 + 2.2 * AND + priors

- **Base rate**: a plain story gets -1.4, i.e. about 20% chance of reaching 20 points (train: 22%).
- **u0**: the link is an ordinary external site (not big news, GitHub or a blog platform).
- **u1 - u2**: title-length ramp, 0 at 7 words or fewer, 1 at 12 or more.
- **u3 - u4**: hour ramp, 0 up to 11 UTC, 1 from 15 UTC on (US daytime and evening).
- **u5**: small hand-set priors (offset +3, removed at the read-out): Show HN -0.3, Ask HN -0.2, number -0.2,
  question -0.2, year/pdf tag +0.3, big news -0.5, GitHub -0.2, blog platform -0.2.
- **Layer 2, unit 0 (AND)**: relu(u0 + length ramp + hour ramp - 2), so all three must hold.
- **Layer 2, unit 1**: passes u5 through.

In practice: "popular" is predicted for an ordinary site, posted from about 15 UTC, with a title of 11+ words.
Weekday is unused. Maximum confidence is about 0.7-0.75, deliberately modest.

Caveats: in-sample accuracy is 27/32 (0.844) against 25/32 for always "not", a gain of two rows. The AND and its
thresholds were chosen after reading all 32 labelled rows, so expect lower accuracy on new data. The priors are
domain judgement, mostly untestable here (no Ask HN or question titles in train). Try 1 (0.8125) had a sign
error in the u5 centring; try 2 only fixed that.
