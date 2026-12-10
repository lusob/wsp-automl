# Circuit: storm-persistence score (14 -> 6 relu -> 2)

The model adds up three facts about today's weather into one "storm score". Tomorrow is called windy when the score is above about 1.2.

Layer 1 has 3 relu pairs. Each pair passes one feature through around a centre value: one unit takes the part on the windy side and the other takes the part on the calm side.
- u0/u1 **gust persistence**: (today's max gust − 42 km/h) / 5. Windy weather systems usually last 1–2 days, so this is the strongest term.
- u2/u3 **moist, stormy air**: (mean humidity − 65 %) / 10. Wet, cloudy fronts and depressions bring gusty days.
- u4/u5 **low pressure**: (1015 hPa − sea-level pressure) / 8. Lower pressure means a depression is nearby.

Read-out: logit(windy) = 0.8 · (u0 − u1 + u2 − u3 + u4 − u5 − 1.2). logit(calm) = 0.
The scale of 0.8 keeps the logits sensible: a score of 3 or more gives about 0.9 probability of windy.

Result on the 32 training rows (in-sample): 90.6 % accuracy (trivial baseline 68.8 %).
- Two calm days were predicted windy. Both had high gusts and were humid: a subtropical day in November and a mid-latitude day in October.
- One windy day was predicted calm. It was a dry day in November at 42.5 km/h, right at the boundary.

I left these errors in on purpose rather than add special-case rules.
