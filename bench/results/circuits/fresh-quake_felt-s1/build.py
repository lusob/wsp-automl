"""build.py — hand-written 'was it felt?' circuit.

Layer 1: magnitude / distance / depth ramps and "degrees outside region R" units.
Layer 2: soft region membership relu(1 - 2*outside) and magnitude gated by region.
Read-out: one log-odds score s for `felt`, split as logits (+s/2, -s/2).
All slopes and thresholds are domain-knowledge choices in raw units.
"""
import numpy as np
import lib

net = lib.Net([40, 24], act="relu")
L1, L2 = {}, {}
MAG, DEP, LAT, LON, NEAR = "magnitude", "depth_km", "latitude", "longitude", "nearest_station_deg"


def ramp(name, slopes, const, text):
    """Layer-1 unit relu(sum slope*raw + const), written in raw units."""
    u = L1[name] = len(L1)
    b = const
    for f, s in slopes.items():
        net.W[0][u, lib.feat(f)] = lib.per_raw(f, s)
        b += s * lib.raw(f, 0.0)
    net.b[0][u] = b
    net.describe(0, u, text)


score_bias = 0.0


def combine(name, weights, const, readout, text):
    """Layer-2 unit relu(sum w*layer1 + const), contributing `readout` to the felt log-odds."""
    u = L2[name] = len(L2)
    for k, w in weights.items():
        net.W[1][u, L1[k]] = w
    net.b[1][u] = const
    net.W[2][0, u], net.W[2][1, u] = readout / 2, -readout / 2
    net.describe(1, u, text)


# ---------- layer 1: physical ramps ----------
ramp("m", {MAG: 1}, -2.5, "magnitude above 2.5")
ramp("m45", {MAG: 1}, -4.5, "magnitude above 4.5")
ramp("below4", {MAG: -1}, 4.0, "magnitude below 4")
ramp("close", {NEAR: -1}, 2.0, "station closer than 2 deg (land / inhabited)")
ramp("gap03", {NEAR: 1}, -0.3, "nearest station beyond 0.3 deg")
ramp("remote", {NEAR: 1}, -2.0, "nearest station beyond 2 deg (open ocean / remote)")
ramp("deep", {DEP: 0.01}, -1.0, "depth beyond 100 km, per 100 km")


# ---------- layer 1: degrees outside each region ----------
def box(region, south, north, west, east):
    """Edges in degrees; None = open side. Returns the names of the 'outside' units."""
    names = []
    for side, f, sign, edge in (("S", LAT, -1, south), ("N", LAT, 1, north),
                                ("W", LON, -1, west), ("E", LON, 1, east)):
        if edge is not None:
            n = f"{region}_{side}"
            ramp(n, {f: sign}, -sign * edge, f"degrees beyond {side} edge of {region}")
            names.append(n)
    return names


conus = box("conus", None, 49.3, -125.0, -66.0)
# Mexican border / Gulf coast slants: lat = 32.5 - 0.3*(lon + 117)
ramp("conus_S", {LAT: -1, LON: -0.3}, 32.5 - 0.3 * 117, "degrees south of the slanted US-Mexico border")
conus.append("conus_S")
delaware = box("delaware", 31.0, 32.5, -105.0, -103.0)
hawaii = box("hawaii", 18.7, 22.5, -160.5, -154.5)
prico = box("puerto_rico", 17.0, 19.8, -68.5, -64.0)
alaska = box("sc_alaska", 59.7, 65.5, -153.0, -146.0)
europe = box("europe_med", 35.0, 47.5, -10.0, 45.0)
tonga = box("tonga", None, -10.0, None, -100.0)
ramp("calif_E", {LON: 1, LAT: 1.35}, 120 - 1.35 * 39, "degrees east of the slanted California-Nevada line")
ramp("east_W", {LON: -1}, -100.0 + 1.0, "degrees west of 99W (outside central/eastern US)")


# ---------- layer 2 ----------
def inside(name, edges, readout, text):
    combine(name, {e: -2.0 for e in edges}, 1.0, readout, text)


def gated(name, what, edges, readout, text):
    combine(name, {what: 1.0, **{e: -10.0 for e in edges}}, 0.0, readout, text)


# Worldwide default: M4.5 rarely reported, about even odds just above M5, likely by M6.
combine("mag", {"m": 1}, 0, 0.5, "magnitude above 2.5, everywhere")
combine("mag_big", {"m45": 1}, 0, 1.6, "extra magnitude effect above 4.5")
combine("inhabited", {"close": 1, "below4": -2}, 0, 0.6, "M4+ AND close to a station")
combine("not_remote", {"remote": -1 / 6}, 1, 1.8, "not remote (fades to 0 at 8 deg from a station)")
combine("deep", {"deep": 1}, 0, -0.4, "deep event, weak shaking at surface")
score_bias = -2.6 - 1.8

# Contiguous US: about even odds already at M2.5, steep in magnitude.
inside("in_conus", conus, 2.5, "inside contiguous US")
gated("mag_conus", "m", conus, 1.0, "magnitude if in contiguous US")
gated("sparse_conus", "gap03", conus, -1.2, "distance to station if in contiguous US (empty area)")
inside("in_calif", conus + ["calif_E"], 0.6, "California (dense population, many reporters)")
inside("in_east", conus + ["east_W"], 0.7, "central/eastern US (low attenuation)")
inside("in_delaware", delaware, -1.5, "Delaware Basin, W Texas (induced, few residents)")

# Other US territory with many small catalogued events.
inside("in_hawaii", hawaii, 2.8, "Hawaii")
gated("mag_hawaii", "m", hawaii, 1.0, "magnitude if in Hawaii")
inside("in_pr", prico, 1.0, "Puerto Rico / Virgin Islands")
gated("mag_pr", "m", prico, 1.1, "magnitude if in Puerto Rico")
inside("in_alaska", alaska, 1.1, "south-central Alaska (Anchorage-Fairbanks)")
gated("mag_alaska", "m", alaska, 1.0, "magnitude if in south-central Alaska")

# Rest of world adjustments.
inside("in_europe", europe, 1.2, "Mediterranean Europe / Turkey (populated, reports common)")
inside("in_tonga", tonga, -1.0, "Tonga-Kermadec / S Pacific (few people)")

net.b[2][:] = [score_bias / 2, -score_bias / 2]
net.save()
