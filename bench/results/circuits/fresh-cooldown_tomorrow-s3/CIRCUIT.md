# Circuit: "is a front approaching?" (14 -> 3 -> 1 -> 2, sigmoid)

Domain rule: tomorrow's max drops by >=2 C when a front/trough reaches an extratropical site.
Today that shows up as falling pressure, and today's temperature has not yet dropped.

**Layer 1 (sharp sigmoid steps)**
- u0 `pressure falling`: 24 h pressure change < -0.05 hPa (step width ~0.025 hPa).
- u1 `extratropical`: |latitude| > 32 deg (fronts are rare in the deep tropics).
- u2 `not already cooled`: today's tmax change > -2 C (if it already dropped, the cold air is here, so there's no further drop).

**Layer 2**
- h `front approaching` = sigmoid(6*(u0+u1+u2) - 15): an AND gate. It is ~0.95 when all three are on and ~0.05 when only two are.

**Read-out**
- logit(cooler) - logit(not) = -3 + 4*h.
  Gate off: about -3 (p(cooler) ~5%, the base rate outside front setups).
  Gate on: about +0.8 (p(cooler) ~69%).

In-sample: 29/32 = 90.6% (trivial baseline 84.4%). It catches 4 of 5 cooler days.
Misses: a subtropical (23.5 deg) November cooling with rising pressure.
False alarms: a southern-hemisphere winter rain day already at 9 C, and a falling-pressure day that turned out mild.
I did not patch these, to avoid fitting single rows.
