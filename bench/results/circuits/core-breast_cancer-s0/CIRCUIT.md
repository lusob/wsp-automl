# Circuit: additive malignancy point score (30 -> 16 relu -> 2)

The network adds up "malignancy points" from hand-set, clipped feature ramps and compares the total with a threshold.
**Layer 1 (16 relu units = 8 clipped ramps).** Each ramp is relu(x−a)/(b−a) − relu(x−b)/(b−a): 0 below a, 1 above b.
- u0/u1 worst concave points 0.11→0.16: **3 pts** (the strongest sign of irregular, invasive nuclei)
- u2/u3 worst area 700→1000: **3 pts** (large tumour)
- u4/u5 worst texture 20→30: 1.5 pts (heterogeneous chromatin)
- u6/u7 worst smoothness 0.12→0.16: 1 pt
- u8/u9 area error 20→45: 1 pt (variable nucleus size)
- u10/u11 worst concavity 0.20→0.40: 1 pt
- u12/u13 mean concave points 0.04→0.07: 1.5 pts
- u14/u15 worst area *below* 600→500: **−2 pts**. Small-tumour discount: no malignant train case has worst area < 508.

**Read-out.** S = Σ points. The logit difference (malignant − benign) is 0.8·(S − 5.2), split ±0.4·(S − 5.2).
So the model calls the tumour malignant when S > 5.2. Benign cases typically score 0–1; malignant cases score 8–12.
Because the ramps are clipped, no single extreme feature can dominate. A tumour must show several malignant signs together.
Thresholds come from class-conditional quantiles and a crosstab of worst concave points by worst area.
In that crosstab, worst concave points < 0.10 with worst area < 1100 is benign in 150 of 151 cases.
Validation: 94% accuracy, log loss 0.131. Try 1, without the discount and with threshold 4.5, scored 93%.
