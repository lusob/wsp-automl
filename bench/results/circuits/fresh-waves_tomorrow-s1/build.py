"""build.py — hand-written estimate of tomorrow's max wave height, compared with 2.5 m.

Layer 1 makes physical ingredients, layer 2 turns "estimated height - 2.5 m" into
capped evidence, the read-out converts that into logits. All coefficients are
round numbers chosen from wave physics (persistence, decay, wind growth).
"""
import lib

WAVE, SWELL = "wave_height_max_today_m", "swell_height_max_today_m"
PERIOD, WIND0 = "wave_period_max_today_s", "wind_max_today_kmh"
WIND1, DP = "wind_max_tomorrow_kmh", "pressure_change_24h_hpa"

net = lib.Net([7, 3], act="relu")


def ramp(u, name, thr, above=True):
    """Unit u = raw-unit distance of `name` above (below) thr."""
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, 1.0), above=above)


# --- layer 1: ingredients, in raw units ---
# unit 0: persistence of today's sea (m); swell decays more slowly than wind sea,
# long periods carry further. Always positive, so the relu passes it through.
terms = [(WAVE, 0.65, 0.0), (SWELL, 0.10, 0.0), (PERIOD, 0.04, 9.5)]
net.b[0][0] = 0.25
for name, slope, ref in terms:
    net.W[0][0, lib.feat(name)] = lib.per_raw(name, slope)
    net.b[0][0] += slope * (lib.spec["features"][lib.feat(name)]["mean"] - ref)
net.describe(0, 0, "persisting sea (m): 0.25 + 0.65 wave + 0.10 swell + 0.04 (period - 9.5)")

ramp(1, WIND1, 25)
net.describe(0, 1, "tomorrow's wind above 25 km/h: wind-sea growth")
ramp(2, WIND1, 45)
net.describe(0, 2, "tomorrow's wind above 45 km/h: extra growth (height ~ wind squared)")
ramp(3, WIND0, 30)
net.describe(0, 3, "today's wind above 30 km/h: part of today's sea is short wind sea that dies down")
ramp(4, WIND0, 30, above=False)
net.describe(0, 4, "today's wind below 30 km/h: today's sea is swell and persists")
ramp(5, DP, 0)
net.describe(0, 5, "rising pressure (hPa): storm moving away")
ramp(6, DP, 0, above=False)
net.describe(0, 6, "falling pressure (hPa): storm approaching")

# --- layer 2: estimated height H = sum(coef * ingredient), hinged around 2.5 m ---
H = [1.0, 0.03, 0.02, -0.01, 0.01, -0.02, 0.02]
for u, (sign, thr) in enumerate([(1, 2.5), (-1, 2.5), (1, 3.5)]):
    for i, c in enumerate(H):
        net.W[1][u, i] = sign * c
    net.b[1][u] = -sign * thr
net.describe(1, 0, "metres by which estimated height exceeds 2.5 m")
net.describe(1, 1, "metres by which estimated height falls short of 2.5 m")
net.describe(1, 2, "metres above 3.5 m: flattens the evidence so logits stay sensible")

# --- read-out: logit difference (rough - moderate) = 3.5 per metre, flatter above 3.5 m ---
K = 3.5
for u, c in enumerate([K, -K, -0.7 * K]):
    net.W[2][1, u] = c / 2
    net.W[2][0, u] = -c / 2

net.save()
