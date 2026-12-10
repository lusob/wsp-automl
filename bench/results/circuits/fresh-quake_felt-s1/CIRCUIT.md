# How the model decides (try 1; 8 -> 40 -> 24 -> 2, relu)
The network adds up one log-odds score `s` for "felt"; logits are (+s/2, -s/2), so it predicts `felt` when s > 0.
- **Layer 1:** ramps (magnitude, station distance, depth beyond 100 km) and "degrees outside region R" units, one per edge.
- **Layer 2:** soft region membership, `relu(1 - 2*outside)`, and magnitude that only counts inside a region.
- **Worldwide default:** s = -2.6 at M2.5, +0.5 per magnitude, +1.6 more per magnitude above 4.5 (even odds near M5.3).
- **Setting:** M4+ within 2 deg of a station raises s; remoteness lowers it by up to 1.8; depth beyond 100 km lowers it.
- **Contiguous US:** +2.5 and a steeper magnitude slope, so about even odds at M2.5. California and the central/east add
  more; a distant nearest station (empty area) and the Delaware Basin in west Texas subtract.
- **Hawaii, Puerto Rico, south-central Alaska:** own offsets and steeper slopes (even odds near M2.5, M3.5, M3.5).
- **Elsewhere:** Mediterranean Europe gets a bonus; Tonga / South Pacific gets a penalty.
- **Unused inputs:** n_stations, azimuthal_gap_deg, utc_hour.

**Source of the numbers:** mostly prior knowledge of reporting habits. All 32 rows were read first, and a few values
(Delaware Basin, station-distance terms) were set by hand with specific rows in mind. Hawaii, Puerto Rico, south-central
Alaska and Europe have no training rows, so those parts are untested.
**In-sample:** 31/32 correct, log loss 0.285. The miss is an unreported M6.4 near New Guinea, left unpatched on purpose.
