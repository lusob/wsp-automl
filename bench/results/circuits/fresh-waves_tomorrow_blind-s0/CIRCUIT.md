# Circuit

One hidden layer, 8 relu units, in 4 pairs (`relu(s)`, `relu(-s)`). Each pair passes one group score through
unchanged, so the model is **linear**: an additive evidence score in z units.

- u0/u1, f4/f9 level: `0.7*f4 + 0.8*f9 - 0.1*f11`. High favours c1, low favours c0.
- u2/u3, f2/f10: `-0.8*f2 + 0.6*f10`. Low f2 and high f10 favour c1; the opposite favours c0.
- u4/u5, f1/f5 level: `0.4*f1 + 0.2*f5`. High weakly favours c1.
- u6/u7, f8: `0.3*f8`. High weakly favours c1.

Read-out: `logit(c1) - logit(c0) = 1.4 * (sum of group scores + 1.2)`. The +1.2 makes an average row lean c1,
the majority class. f3, f6 and f7 are unused: f3 and f6 barely differ by class, f7 only weakly.

How the weights were set: signs and rough sizes come from class-mean differences, shared within correlated groups.
Before the first try, about ten training rows were scored by mental arithmetic with draft weights; the f8 weight was
then lowered from 0.4 to 0.3 because of one borderline c1 row (f8 = -50.8, f10 = -10.8). No fitting code was run.

Result: try 1 of 10, accuracy 32/32, log loss 0.079. This is **in-sample** (the same rows used to choose the weights),
so expect lower accuracy on new data. Two rows are near the boundary (p about 0.59), where the groups disagree.
