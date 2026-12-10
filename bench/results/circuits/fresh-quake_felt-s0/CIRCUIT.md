# Circuit: "did anyone report feeling it?" (8 -> 62 -> 40 -> 2, relu)

The network adds up a log-odds score for `felt`; the two logits are +score/2 and -score/2.

- **Prior**: -2.95 at M2.0, i.e. not felt unless something argues otherwise.
- **Layer 1 (62 hinges)**: latitude, longitude, magnitude, depth and nearest-station distance relative to fixed knots,
  in raw units. Regions share the latitude/longitude knots.
- **Magnitude (2 units)**: +0.5 per unit, plus another +1.7 per unit above M4.6.
- **Reporting regions (26 units)**: soft lat/lon boxes that add to the score. US regions and Puerto Rico also gain with
  magnitude, so small events there can be felt (West Coast, East, Oklahoma, Hawaii strong; Texas, Puerto Rico weaker;
  Alaska from about M3). Elsewhere boosts are fixed: large for India, New Zealand, Mediterranean, Australia, Colombia;
  small for Japan, Java/Sumatra, Mexico.
- **Remote regions (10 units)**: soft boxes that subtract (Mid-Atlantic, Tonga, Southern Ocean, East Pacific, Aleutians...).
- **Depth (1 unit)**: -0.4 per 100 km beyond 70 km.
- **Near station AND M>=4 (1 unit)**: up to +0.6, a proxy for being on land near people.
- **Unused**: n_stations, azimuthal gap, UTC hour.

**Provenance**: gains are judgement calls from general seismological knowledge, not a fit, but all 32 rows were read first.
The Japan and Central America gains were set lower because of not-felt rows there (M4.9 Kyushu, M4.8 Guatemala), and the
US West Coast edge was checked against two offshore rows. The 32/32 score (try 1) is in-sample; most boxes contain no rows.
