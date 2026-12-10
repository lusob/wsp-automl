# River-rise circuit (10 -> 12 -> 5 -> 2, relu)

**Idea:** rivers keep doing what they are doing, rain pushes them up, and small rivers fall quickly after a spike.

**Layer 1 (12 units):** six pairs of hinges. Each pair forms a ramp from 0 to 1 that then stays flat, so outliers cannot dominate:
1-day change (-2 to +2%), 3-day change (-5 to +5%), rain tomorrow (1 to 8 mm), rain today (4 to 12 mm),
small river (discharge 100 down to 20 m3/s), sharp 1-day spike (+5 to +10%).

**Layer 2 (5 units):**
- u0 1-day trend up (+1.8), u1 3-day trend up (+1.7), u2 rain tomorrow (+1.5), u3 heavy rain today (+1.5)
- u4 flash recession (-1.5): small river AND sharp spike AND NOT rain tomorrow

**Read-out:** logit(rising) - logit(not_rising) = -3.0 + the weighted sum above. One signal alone is never enough;
"rising" needs both trends clearly up, or a partial trend plus rain.

**Not used:** latitude, month, temperature, 3-day and 7-day rain (weak or redundant in 32 rows).

**Result:** 1 of 10 tries used; 29/32 correct (0.906, log loss 0.333) against 0.750 for the majority class. This is in-sample:
thresholds and weights were set by hand after reading all 32 rows, so expect lower accuracy on new data.
**Known misses:** two near-flat dry days at latitude 33.3 that rose, and one wet, spiking small river that did not.
