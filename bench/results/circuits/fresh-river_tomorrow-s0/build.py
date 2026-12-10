"""build.py — hand-written river-rise circuit.

Layer 1: pairs of hinges; (first - second) is a ramp clipped to [0, 1].
Layer 2: named hydrological rules, i.e. single ramps or ANDs of ramps.
Output : evidence for `rising`, split symmetrically over the two logits.
"""
import lib

net = lib.Net([18, 8], act="relu")
ramps = {}


def ramp(name, col, lo, hi):
    """Clipped ramp: 0 at raw value `lo`, 1 at `hi` (hi < lo gives a falling ramp)."""
    u = 2 * len(ramps)
    above = hi > lo
    scale = lib.spec["features"][lib.feat(col)]["std"] / abs(hi - lo)
    lib.hinge(net, 0, u, col, lo, scale=scale, above=above)
    lib.hinge(net, 0, u + 1, col, hi, scale=scale, above=above)
    net.describe(0, u, f"{name}: {col} {'above' if above else 'below'} {lo} (ramp start)")
    net.describe(0, u + 1, f"{name}: {col} {'above' if above else 'below'} {hi} (subtracted to clip at 1)")
    ramps[name] = u


ramp("up", "discharge_change_1d_pct", 0, 4)
ramp("down", "discharge_change_1d_pct", 0, -20)
ramp("spike", "discharge_change_1d_pct", 20, 100)
ramp("crest", "discharge_change_3d_pct", 100, 350)
ramp("sizeable", "discharge_today_m3s", 10, 100)
ramp("small", "discharge_today_m3s", 200, 50)
ramp("rain", "precip_tomorrow_mm", 1, 10)
ramp("tropical", "abs_latitude", 32, 25)
ramp("wet_season", "month", 10, 9)

EVIDENCE = {}


def rule(u, parts, evidence, text):
    """Layer-2 unit: AND of ramps, relu(sum - (n - 1)), with its log-odds for `rising`."""
    for p in parts:
        net.W[1][u, ramps[p]] += 1.0
        net.W[1][u, ramps[p] + 1] -= 1.0
    net.b[1][u] = -(len(parts) - 1)
    net.describe(1, u, f"{text} ({evidence:+.1f} log-odds of rising)")
    EVIDENCE[u] = evidence


rule(0, ["up"], 0.4, "flow already rose today (weak evidence on tiny streams)")
rule(1, ["up", "sizeable"], 2.2,"flow rose today AND sizeable river: the rise persists")
rule(2, ["down"], -1.0, "flow is receding")
rule(3, ["spike"], -1.5, "one-day spike: flashy stream falls back")
rule(4, ["crest"], -2.0, "huge 3-day rise: flood crest is passing")
rule(5, ["small", "rain"], 2.4, "rain tomorrow AND small river: quick runoff response")
# Needs a real river as well, so dry low-latitude creeks do not trigger it.
rule(6, ["tropical", "wet_season", "sizeable"], 2.0, "low latitude AND Jul-Sep AND sizeable: monsoon flood rise")

PRIOR = -1.6
for u, e in EVIDENCE.items():
    net.W[2][0, u] = -e / 2
    net.W[2][1, u] = e / 2
net.b[2][0] = -PRIOR / 2
net.b[2][1] = PRIOR / 2

net.save()
