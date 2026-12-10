# River-rise circuit (10 -> 12 -> 4 -> 2, relu)

Log-odds of "rising" = -2.0 + 2.6·persistence + 3.0·rain + 1.6·monsoon - 0.8·tropical-dry.

**Layer 1: detectors** (u0-u9 are relu pairs whose difference is a 0..1 ramp)
- u0/1 rising today: 1-day change from 0% to 2%.
- u2/3 slowing down: 3-day change minus 3.5 x 1-day change, from 3 to 10 (the crest is passing).
- u4/5 rain index: last 3 days + today + tomorrow, from 8 to 25 mm.
- u6/7 not a tiny stream: 20 to 100 m3/s. u8/9 big river: 1000 to 3000 m3/s.
- u10 tropical (latitude below 25). u11 months after August.

**Layer 2: rules**
- h0 persistence: rising today and not slowing down; at most half strength on tiny, flashy streams.
- h1 effective rain: the rain index, less 0.5 on big rivers, where local rain matters less.
- h2 monsoon: tropical and July/August. h3 tropical-dry: tropical with no local rain, a small penalty.

**Evidence:** 31/32 on try 1 of 10, but in-sample. I read all 32 rows and checked the rules against them by hand while
choosing thresholds and weights, so expect lower accuracy on new data. The weakest parts are h2/h3 (season split rests on
four rows at latitude 15.6) and the slowing-down cut-offs (two rows). The miss (41.66 deg, November) was left alone on purpose.
