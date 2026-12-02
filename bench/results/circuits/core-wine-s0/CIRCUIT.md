# Wine cultivar circuit (13 → 10 tanh → 3)

**Layer 1** has 10 soft threshold detectors. Each one is `tanh(scale·(z − z_thr))`, which is about +1 above its threshold and about −1 below it. The thresholds were chosen from the class-conditional ranges in the training data:
- u0 flavanoids > 1.45: cultivar 2 always lies below (its max is 1.39). u1 flavanoids > 2.4: cultivar 0 lies above.
- u2 colour intensity > 3.8: cultivar 1 lies below, and no cultivar-2 wine is that pale. u7 colour > 7.5: very dark, only cultivar 2.
- u3 proline > 750: the key cultivar-0 marker (its min is 780). u4 alcohol > 12.9: cultivar 1 is mostly below.
- u5 hue > 0.80 and u6 OD280/315 > 2.2: cultivar 2 lies below on both.
- u8 ash > 2.08: in training, only cultivar 1 has ash below this. u9 alcalinity > 17.5: cultivar 2 is never below 18.

**Read-out.** Each logit is a sum of signed votes. A weight w on a detector adds +w to the class when the wine is above the threshold and −w when it is below.
- cultivar 0: +2.2·(high proline) +0.8·(high flavanoids) −0.3·(very dark colour).
- cultivar 1: −1.5·(coloured, not pale) −0.8·(high alcohol) −0.8·(high proline), plus a one-sided low-ash bonus. The weight is −1 with bias +1, so typical wines get about 0 and wines with ash below 2.08 get +2.
- cultivar 2: −1.5·(flavanoids above 1.45) −0.8·(high hue) −0.8·(high OD) −0.3·(high flav) +1.0·(not pale) +0.4·(very dark), plus a one-sided low-alcalinity penalty (weight +0.8, bias −0.8, so −1.6 when alcalinity is below 17.5).

Typical wines get logit gaps of about 4–6. Borderline wines, such as those with flavanoids near 1.4 or proline near 700, get smaller margins.

**History.** Try 1 used the 8 core detectors and scored 87%: pale cultivar-1 wines were called cultivar 2, and one low-proline wine was called cultivar 0. Try 2 added a pale-colour veto on cultivar 2 and a stronger proline vote, scoring 93.5%. Try 3 added the two one-sided ash and alcalinity cues and scored 100% on validation (log loss 0.073).
