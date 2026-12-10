# How the circuit decides (8 -> 64 -> 22 -> 2, relu)

The network computes one score s = log-odds of `felt`, written to the logits as (+s/2, -s/2).

**Shaking score** (layer-1 hinges, passed through layer 2)
- Magnitude: +1.6 per unit. Outside every region, M4.5 at 1 deg from a station has s = -1.5.
- Depth: -0.6 per 100 km beyond 60 km.
- Nearest station (proxy for remote/offshore): up to +0.4 when closer than 1 deg, -0.4 per deg from 1 to 5 deg, then flat.
- Station count: +0.4 per 60 stations above 60, flat after 150.

**Region boxes** (layer 1 = distance outside each edge; layer 2 = relu(1 - sum of violations), 1 inside, fading at the border)
- US regions, where people report even small events: California/Nevada +6.3, Hawaii +5.8, Pacific Northwest +5.2,
  US interior/east +4.8 (Permian basin -0.8), southcentral Alaska +3.4, Puerto Rico +3.4. The Aleutians get nothing.
- Populated belts abroad, +0.9 to +1.4: Japan, Indonesia/Philippines, Taiwan, Mediterranean, South Asia, Andes,
  Central America, New Zealand. These still need about M4.7+ close to stations.

Azimuthal gap (redundant with stations) and UTC hour are unused.

**Caveat**: the weights are domain priors, sanity-checked by hand against the 32 training rows, with a few region boosts
nudged (by 0.1-0.2) in the process. In-sample accuracy is therefore optimistic. Most boxes contain no training rows at all.
