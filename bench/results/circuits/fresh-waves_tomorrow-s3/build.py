"""build.py — hand-written wave forecast: estimate tomorrow's max height, compare with 2.5 m."""
import numpy as np
import lib

H, WW = "wave_height_max_today_m", "wind_wave_height_max_today_m"
DH, W0, W1 = "wave_height_change_24h_m", "wind_max_today_kmh", "wind_max_tomorrow_kmh"
GU, DP = "gusts_max_tomorrow_kmh", "pressure_change_24h_hpa"

net = lib.Net([8], act="relu")
effect = np.zeros(8)  # metres of forecast height per unit of activation


def linear(u, slopes, const):
    """unit u = relu(sum slope * raw_feature + const), slopes in raw units."""
    for name, s in slopes.items():
        j = lib.feat(name)
        net.W[0][u, j] = lib.per_raw(name, s)
        const += s * lib.spec["features"][j]["mean"]
    net.b[0][u] = const


# Persistence: today's sea relative to 2.4 m, in metres; regresses to the mean (0.8)
linear(0, {H: 1.0}, -2.4); effect[0] = 0.8
net.describe(0, 0, "today's max wave above 2.4 m (metres)")
linear(1, {H: -1.0}, 2.4); effect[1] = -0.8
net.describe(0, 1, "today's max wave below 2.4 m (metres)")

# Wind forcing tomorrow (wind and gusts averaged; gusts ~ 1.36 x wind), in units of 10 km/h
linear(2, {W1: 0.05, GU: 0.05 / 1.36}, -3.2); effect[2] = 0.25
net.describe(0, 2, "tomorrow's wind above 32 km/h (per 10 km/h): wave growth")
linear(3, {W1: -0.05, GU: -0.05 / 1.36}, 3.2); effect[3] = -0.15
net.describe(0, 3, "tomorrow's wind below 32 km/h (per 10 km/h): little growth")
linear(4, {W1: 0.05, GU: 0.05 / 1.36}, -4.2); effect[4] = 0.20
net.describe(0, 4, "tomorrow's wind above 42 km/h: extra, growth is superlinear")

# Wind dropping by more than 5 km/h: the sea decays
linear(5, {W0: 0.1, W1: -0.1}, -0.5); effect[5] = -0.25
net.describe(0, 5, "wind falls by >5 km/h from today to tomorrow: sea decays")

# Trend: a sea already falling keeps falling
linear(6, {DH: -1.0}, -0.2); effect[6] = -0.15
net.describe(0, 6, "waves fell by more than 0.2 m in the last 24 h: decay continues")

# Pressure falling quickly: approaching low
linear(7, {DP: -0.1}, -0.3); effect[7] = 0.05
net.describe(0, 7, "pressure fell by more than 3 hPa (per 10 hPa): approaching low")

# Forecast height minus 2.5 m -> logit. Error of ~0.5 m means about 3.5 logits per metre.
SLOPE = 3.5
net.W[1][1] = SLOPE / 2 * effect
net.W[1][0] = -SLOPE / 2 * effect
net.save()
