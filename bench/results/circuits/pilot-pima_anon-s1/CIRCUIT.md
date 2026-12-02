# Circuit: hand-set diabetes risk score (8 -> 15 relu -> 2)

The features look like the Pima diabetes data: f1 pregnancies, f2 glucose, f3 blood pressure, f6 BMI,
f7 diabetes pedigree, f8 age. f4 (skin) and f5 (insulin) are unused (often 0 = missing).

**Layer 1, units 0–11 (linear pass-through).** Each used feature gets a relu pair, relu(z) and relu(−z), so the
read-out can apply a signed linear weight. Read-out slopes per raw unit (toward c1): glucose +0.035, BMI +0.09,
pregnancies +0.12, pedigree +0.9, age +0.015, blood pressure −0.013. These are textbook clinical directions and
magnitudes; the intercept is −8.4 (on the raw scale) and is folded into the c1 output bias.

**Unit 12 − unit 13 (elevated-glucose step).** Two glucose hinges at 120 and 135 mg/dL, subtracted, give a ramp
clipped to [0,1]. It adds up to +0.9 to the c1 logit, so risk accelerates once glucose is above about 130.

**Unit 14 (pedigree cap).** A hinge above pedigree 1.2 cancels any further pedigree risk, so extreme outliers
can't dominate.

**Output.** c0 logit = 0. c1 logit = the summed risk score. Predict c1 when the score is above 0.
In-sample accuracy is 81.25% (baseline 65.6%). The remaining errors are rows that contradict the clinical pattern
(for example, very high glucose and BMI labelled c0), and I left them alone to avoid overfitting.
