# Circuit: "warm sector ahead of a cold front" detector

Network: 14 -> 5 (sigmoid) -> 2. No training; every weight set by hand in build.py.

Idea: tomorrow's max drops by >= 2 C when today is a warm, windy, mid-latitude day under low and
falling pressure, i.e. the warm sector just before a cold front passes.

Layer 1 (each unit is a soft step, sigmoid of scaled z-distance from a threshold):
- u0 low pressure: MSL pressure below ~1013.5 hPa (trough/low nearby).
- u1 falling pressure: 24 h change below ~-1.5 hPa (system approaching).
- u2 hot day: Tmax above ~25.5 C (a warm air mass that has room to cool).
- u3 mid-latitudes: |latitude| above ~25 deg (in the tropics, fronts rarely bring sharp cooling).
- u4 windy: max wind above ~15 km/h (strong pressure gradient).

Read-out: front score S = u0+u1+u2+u3+u4 (0..5). Logit(cooler) = 5*(S - 4.25), logit(not) = 0.
So "cooler" needs essentially all five signs at once (a soft 5-way AND with a little slack:
one weak sign can be made up by the others being strong). The 4.25 threshold also carries the
~16% cooler prior.

Result (in-sample, 32 rows): 100% accuracy, log loss 0.049. Closest calls: a cool (23.9 C) windy
low at 51 N (not cooler) and a 16 km/h-wind, 1001 hPa NYC day (cooler).
