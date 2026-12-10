# Circuit: "c0 is a narrow five-way profile"

Network: 14 -> 5 (sigmoid) -> 2. The rare class c0 (5/32 rows) shows up only when five conditions
all hold together. Every c0 row meets all five. No c1 row meets more than four.

Layer 1: one soft step per condition, slope 6 per std, thresholds placed in the gaps between the classes:
- u0: f2 below 36.9 (low f2)
- u1: f3 above -497.9 (high f3)
- u2: f6 above 15 (f6 at one of its upper levels, 16/17.7/19.5)
- u3: f9 below 42.3 (low f9)
- u4: f11 above 52.5 (high f11)

Read-out (a soft AND): logit(c0) = 6 * (u0+u1+u2+u3+u4 - 4.3) and logit(c1) = 0.
If all five fire, c0 leads by about +4. If one is clearly missing, the count is at most about 4.0,
so c1 wins. The default is c1, which matches the 84% majority.

Result on the training rows (in-sample, try 2): accuracy 1.00, log loss 0.03. The closest calls are
c1 rows that meet four of the five conditions (e.g. f11 only 51.9). The thresholds sit close to the
class boundaries, so expect some errors on new data.
