# Circuit (13 -> 8 relu -> 2)

Only the c1 logit is used. The c0 logit is fixed at 0, so c1 logit = log-odds of c1.

**Evidence score (units 0, 1, 4, 5).** This is a hand-set linear score in z units. Each sign follows the class-conditional mean:
s = -0.9·f13 - 0.5·f6 - 0.5·f9 + 0.5·f4 - 0.4·f3 - 0.4·f10 - 0.3·f5 - 0.3·f2.
Low f13, f6, f9, f3, f10, f5 and f2, and high f4, all point to c1.
- u0 = relu(s) and u1 = relu(-s) pass the score through.
- u4 = relu(s-2) and u5 = relu(-s-2) are subtracted to clip it to [-2, 2]. One extreme row can't then produce a huge logit.
- Read-out: +1.0 logit per score unit.

**f13 step (units 2, 3).** f13 below -19.85 is the cleanest single split (10/13 c1 below, 4/19 above). The threshold sits in the gap between f13 levels -20.11 and -19.58. u2 - u3 is two offset steep ramps forming a 0..1 step. Read-out: +1.5.

**Lowest f6 level (units 6, 7).** f6 takes 5 discrete values, and its lowest one (12.53) is 4/4 c1. u6 - u7 is a 0..1 step for f6 < ~13.2. Read-out: +2.5.

**Bias.** log(14/18) - 0.75. That's the class prior, minus about half the f13 step so the step is centred.

**Result (in-sample, 32 rows).** 75% accuracy (majority baseline 56%), log loss 0.536.
The remaining errors go against all the main signals, e.g. c1 days with f13 at its cap (-16.91) and a negative score. I left them alone instead of fitting single rows.
