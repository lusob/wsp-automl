# Circuit: one hand-set log-odds score (59 -> 2 relu -> 2)

The model is a hand-written additive scorecard (a naive-Bayes-style score with shrinkage) giving the log-odds of class c1:

s = log(22/10) prior (+0.79)
  + f2:  L0 −1.5 (4/5 c0, strongest bad signal), L2 +0.8 (14/16 c1), L3 −0.3
  + f9:  L1 +0.8 (9/9 c1), L2 +0.5, L0 −0.4 (only 50% c1)
  + f6:  L2 +0.8 (9/9 c1), L1 −0.3
  + f3:  L2 −0.5, L1 +0.3
  + weaker, heavily shrunk signals: f17=L1 −0.4, f20=L0 −0.3, f18=L1 +0.3

Hidden layer (relu pair, so the score can pass through unchanged):
- u0 = relu(s): the evidence for c1 (good) beyond zero.
- u1 = relu(−s): the evidence for c0 (bad).

Read-out: logit_c1 = 0.5·(u0 − u1), logit_c0 = −0.5·(u0 − u1). Their difference is exactly s,
so the model predicts c0 only when the bad-level evidence (mainly f2=L0, or f2 not L2 combined with
f9=L0 / f6=L1 / f3=L2) outweighs the prior.

The numeric features carry little class signal in these 32 rows, so they are left out on purpose.
In-sample: 81.25% accuracy (majority baseline 68.75%), log loss 0.337. The remaining errors are c0 rows
whose strong features look like typical c1 rows. Splitting them off would mean fitting single rows.
