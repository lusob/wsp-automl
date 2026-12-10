"""Hand-written wave forecast: H_tomorrow ~ persisting sea + growth from tomorrow's wind; rough if >= 2.5 m."""
import numpy as np
import lib

net = lib.Net([3], act="relu")


def linear_unit(u, const, terms):
    """unit u = relu(const + sum slope * (raw - ref)), slopes given per raw unit."""
    net.b[0][u] = const
    for name, (slope, ref) in terms.items():
        net.W[0][u, lib.feat(name)] = lib.per_raw(name, slope)
        net.b[0][u] += slope * (lib.z(name, 0.0) * -1) * lib.per_raw(name, 1.0) - slope * ref


# Persisting sea in metres. Swell decays slowly, so it gets extra weight over local wind sea; long periods
# persist better; strong wind today means part of today's height is wind sea that needs continued wind.
linear_unit(0, 0.5, {
    "wave_height_max_today_m": (0.55, 0.0),
    "swell_height_max_today_m": (0.20, 0.0),
    "wave_period_max_today_s": (0.03, 9.2),
    "wind_max_today_kmh": (-0.005, 28.0),
})
net.describe(0, 0, "persisting sea tomorrow (m): 0.5 + 0.55*wave + 0.2*swell, small period (+) and today's wind (-) terms")

# Wave growth from tomorrow's wind is convex in wind speed: 0.02 m per km/h from 22, 0.04 from 30.
linear_unit(1, 0.0, {"wind_max_tomorrow_kmh": (0.02, 22.0)})
net.describe(0, 1, "wind-sea growth (m): 0.02 per km/h of tomorrow's wind above 22")
linear_unit(2, 0.0, {"wind_max_tomorrow_kmh": (0.02, 30.0)})
net.describe(0, 2, "extra growth (m): another 0.02 per km/h of tomorrow's wind above 30")

# Log-odds of rough = K * (estimated height - 2.5 m); K = 3.5 corresponds to a forecast error of about 0.5 m.
K = 3.5
net.W[1][1, :] = K / 2
net.W[1][0, :] = -K / 2
net.b[1][1] = -K / 2 * 2.5
net.b[1][0] = K / 2 * 2.5

net.save()
