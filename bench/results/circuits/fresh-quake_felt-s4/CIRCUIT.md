# Circuit: was the earthquake felt? (8 -> 64 -> 24 -> 2, relu)

The net adds up one number, s = log-odds(felt); logits are (+s/2, -s/2). Baseline: -1.9 for M4.5 in an ordinary place.

- **Layer 1 (64 hinges)**: each measures how far a raw value lies beyond one threshold or one edge of a region.
- **Layer 2 (24 units)**: boxes `relu(1 - violations)` (1 inside a region, 0 outside), saturating ramps, pass-throughs.
- **Magnitude**: +1.9 per unit above 4.5, -1.3 per unit below.
- **Close station AND not small**: up to +1.8 as the nearest station goes from 1.5 to 0 deg (proxy for populated land).
- **Remote / weak shaking**: station 2 to 8 deg away, down to -1.5; gap above 180, -0.45 per 90 deg;
  depth 60 to 250 km, down to -1.5. Widely recorded (50 to 200 stations): up to +0.45.
- **Where small events get reports**: contiguous US and southernmost California +5.2, Hawaii +5.1, west Texas +3.4,
  Puerto Rico +3.2, Anchorage area +2.8.
- **Populated regions abroad**: New Zealand +2.0, Mediterranean/Turkey +1.6, Chile +1.0, Taiwan +0.9, Himalaya/west China +0.8.
- **Empty ocean**: Mid-Atlantic -2.0, East Pacific rise, southern Indian and Southern Ocean -1.5 each,
  western Pacific and Tonga/Kermadec -0.7 each.
- **utc_hour** is unused.

Caveats: weights are hand-set domain estimates, not fitted. They were chosen after reading all 32 training rows, and the
Chile, Taiwan and west China boxes each contain a felt row, so the in-sample 32/32 (try 1 of 10) is optimistic.
Most other boxes contain no training row and are untested here.
