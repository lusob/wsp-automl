# Circuit: "posted in the European-afternoon / US-morning window, and not a Show HN"

Network: 12 -> 5 (relu) -> 2. Logit for `not` is fixed at 0; only the `popular` logit varies.

Layer 1 (hand-set detectors):
- u0..u3 = relu(hour-10), relu(hour-11), relu(hour-16), relu(hour-17), with 1 unit per raw UTC hour.
  Combined as (u0-u1) - (u2-u3), they give an exact 0/1 indicator for **11 <= utc_hour <= 16**,
  i.e. 7am-noon US Eastern, when HN traffic peaks.
- u4 = is_show_hn as raw 0/1. Show HN posts reach 20 points less often (0/7 here).

Read-out (popular logit):
- bias = log(0.16/0.84) ≈ -1.66. Outside the window a story has a ~16% chance and is predicted `not`.
- +2.4 × window indicator. A non-Show-HN story inside the window gets ~68% → predicted `popular`.
- -1.5 × Show HN. This pushes Show HN posts back to `not` even when they're inside the window (~31% chance).

Title length, numbers, question marks, link kind and weekday are ignored on purpose. With 32 rows
their class differences are within noise.

Result (in-sample): accuracy 0.844 (trivial baseline 0.781), log loss 0.398.
