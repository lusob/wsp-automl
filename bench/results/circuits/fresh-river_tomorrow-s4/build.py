"""build.py — hand-written river-rise circuit (see CIRCUIT.md).

Layer 1: pairs of hinges; hinge(lo) - hinge(hi) is a ramp clamped to [0, 1].
Layer 2: clamped ramps and their ANDs. Read-out: hand-set log-odds.
"""
import lib

RAMPS = {  # name: (feature, raw value where ramp = 0, raw value where ramp = 1)
    "momentum": ("discharge_change_1d_pct", 0.0, 1.5),
    "falling": ("discharge_change_1d_pct", -2.0, -12.0),
    "big": ("discharge_today_m3s", 100.0, 500.0),
    "wet3": ("precip_last3d_mm", 3.0, 10.0),
    "rain": ("precip_today_mm", 1.0, 6.0),
    "soil": ("precip_last7d_mm", 5.0, 20.0),
    "storm": ("precip_last3d_mm", 10.0, 50.0),
    "rain_tmrw": ("precip_tomorrow_mm", 1.0, 8.0),
}
names = list(RAMPS)
net = lib.Net([2 * len(RAMPS), 8], act="relu")

for i, (name, (col, lo, hi)) in enumerate(RAMPS.items()):
    scale = 1.0 / abs(lib.z(col, hi) - lib.z(col, lo))
    up = hi > lo
    lib.hinge(net, 0, 2 * i, col, lo, scale=scale, above=up)
    lib.hinge(net, 0, 2 * i + 1, col, hi, scale=scale, above=up)
    word = "above" if up else "below"
    net.describe(0, 2 * i, f"{name}: {col} {word} {lo} (reaches 1 at {hi})")
    net.describe(0, 2 * i + 1, f"{name} clamp: {col} {word} {hi}")


def gate(unit, weights, bias, text):
    """Layer-2 unit = relu(sum of weight * clamped ramp + bias)."""
    for name, w in weights.items():
        i = names.index(name)
        net.W[1][unit, 2 * i] = w
        net.W[1][unit, 2 * i + 1] = -w
    net.b[1][unit] = bias
    net.describe(1, unit, text)


gate(0, {"momentum": 1}, 0, "flow rose today (0..1)")
gate(1, {"momentum": 2, "big": 1, "wet3": 1}, -2, "rose today AND (big river OR wet last 3 days)")
gate(2, {"momentum": 2, "big": 1, "wet3": 1}, -3, "cap for unit 1, keeps it within 0..1")
gate(3, {"rain": 1}, 0, "rain today (0..1)")
gate(4, {"rain": 1, "soil": 1}, -1, "rain today AND wet soil (7-day rain)")
gate(5, {"storm": 1}, 0, "very heavy 3-day rain")
gate(6, {"rain_tmrw": 1}, 0, "rain forecast tomorrow")
gate(7, {"falling": 1}, 0, "flow in steep recession")

# Evidence for "rising" in log-odds; split evenly over the two logits.
READOUT = {0: 1.5, 1: 2.0, 2: -2.0, 3: 1.5, 4: 3.0, 5: 1.0, 6: 1.0, 7: -0.8}
BIAS = -2.2  # dry, steady river: about 10% chance of a >1% rise
for u, w in READOUT.items():
    net.W[2][1, u] = w / 2
    net.W[2][0, u] = -w / 2
net.b[2][1] = BIAS / 2
net.b[2][0] = -BIAS / 2

net.save()
