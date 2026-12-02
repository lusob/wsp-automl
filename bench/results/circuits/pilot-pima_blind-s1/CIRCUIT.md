# Circuit: one hand-set risk score for class c1

Architecture: 8 -> 2 (relu) -> 2. All weights set by hand from class-conditional means (no fitting).

**Risk score** (z units), chosen from the direction and size of each feature's class-mean gap:
`score = -1.0·f5 + 0.7·f7 - 0.5·f8 - 0.4·f2 + 0.6·f4`
- low f5 is the strongest c1 signal (gap about 1.1 std); most rows with f5 < 10 are c1
- high f7, high f4, low f8 and low f2 each push toward c1 (gaps of 0.45–0.7 std)
- f1, f3 and f6 are left out: they separate the classes weakly, and f1/f3 are mostly duplicated by f2/f7

**Hidden layer**: the score goes through a relu pair so the linear score survives the activation.
- u0 = relu(score): how far the row is on the c1 side
- u1 = relu(-score): how far the row is on the c0 side

**Read-out**: logit_c0 = 0; logit_c1 = 1.5·(u0 - u1) + log(11/21).
The bias is the train prior (c1 is the minority class), so a row needs a clearly positive score
(about > 0.43) to be called c1. The 1.5 slope keeps logit gaps at about 2–4 for clear cases.

Result (in-sample, try 2): accuracy 0.844 (majority baseline 0.656), log loss 0.365.
Change from try 1: raised the f4 weight from 0.4 to 0.6, because both rows at the f4 maximum are c1.
The 5 remaining errors are borderline rows. I left them alone rather than fit individual rows.
