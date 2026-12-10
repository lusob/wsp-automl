# Circuit (try 2: 10 -> 10 -> 3 -> 2, relu)

The default answer is `c1` (about 90%). Two rules can switch it to `c0`, and two vetoes can switch them off.

**Layer 1: five detectors**, each a pair of hinges forming a ramp from 0 to 1 that then stays flat:
- u0/u1 `f5` low (-29.1 to -29.3); u2/u3 `f9` high (9.2 to 9.6); u4/u5 `f3` high (-28.04 to -25.57)
- u6/u7 `f1` low (44.13 to 44.07); u8/u9 `f4` high (20.05 to 20.3). These two are the vetoes.

**Layer 2: rules**
- u0: `f5` low AND `f9` high, minus the vetoes
- u1: `f3` high, minus the vetoes
- u2: both rules at once; it cancels most of the double counting, so the rules act as a soft OR

**Read-out:** logit(c0) - logit(c1) = -2.2 + 3.4*u0 + 2.8*u1 - 2.4*u2.
P(c0) is about 0.77 for rule 0 alone, 0.65 for rule 1 alone, 0.83 for both and 0.10 for neither.

**Evidence and limits:** accuracy is 30/32 on the same rows used to choose the thresholds, so expect lower on new data.
The features are anonymous: the rules come from counts in 32 rows, not domain knowledge. Each veto rests on only 5 rows.
Two `c1` rows are left misclassified on purpose. `f2`, `f6`, `f7`, `f8` and `f10` are unused.
