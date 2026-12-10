# Circuit (13 -> 7 relu -> 2)

The model is a risk score, `logit(c1) - logit(c0)`, split evenly over the two logits. It predicts c1 when the score is above 0.

- **Bias -2.2**: c0 is the default when no risk flag is on.
- **u0** (+0.4/std): `f3` above -13, a mild general risk.
- **u1 - u2** (+2.8): `f6` at its high level (a step that saturates at 1).
- **u3** (+2.4): `f7` is L0. Supported by one training row only.
- **u4** (+3.2/std): `f1` low AND `f3` above -9.5.
- **u5** (+3.5/std): `f9` high AND `f3` above -12.5. Supported by one positive row only.
- **u6** (-3.0/std): brake when `f5` is above -29.9; all 9 such training rows are c0.

`f2`, `f4`, `f8` and the other `f7` levels are not used.

Result: 31/32 in-sample (try 1 of 10), log loss 0.219. The rules and weights were chosen by looking at
these same 32 rows, so this is optimistic; expect lower accuracy on new data.
The one miss (c1, `f3`=-8.67, `f4`=13.07) has no flag on and was left alone rather than given its own rule.
