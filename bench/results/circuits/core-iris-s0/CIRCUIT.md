# Iris circuit — two petal rules, 4 ReLU units (4 → 4 → 3)

Only the petal measurements are used. The sepal inputs have zero weight.

**Layer 1 (each pair of ramps makes a clipped step in [0,1])**
- u0 = relu(5·(2.6 − PL)) and u1 = relu(5·(2.4 − PL)). **u0 − u1 = "petal length < 2.5 cm"**.
  In training, setosa petals are at most 1.7 cm and the other species' petals at least 3.0 cm, so this step separates setosa perfectly.
- u2 = relu((PL+PW − 6.2)/0.7) and u3 = relu((PL+PW − 6.9)/0.7). **u2 − u3 = a soft step "PL + PW > 6.55 cm"**,
  a petal-size score that separates virginica (large petals) from versicolor. The ramp is deliberately wide (6.2–6.9 cm)
  because the two species overlap there, so flowers near the boundary get uncertain probabilities, not confident ones.

**Read-out (linear logits)**
- setosa = 5·(u0 − u1)
- versicolor = 2.5 (a constant: this is the default class)
- virginica = 5·(u2 − u3)

So a short-petal flower scores setosa 5 vs versicolor 2.5, and a large-petal flower scores virginica 5 vs versicolor 2.5.
Anything in between stays versicolor, and at a score of 6.55 cm versicolor and virginica are tied.
Validation: 25/27 correct, log loss 0.281. The two errors are the classic overlapping pair:
a virginica with PL+PW = 6.2 and a versicolor with PL+PW = 6.7.
