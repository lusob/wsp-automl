"""build.py — hand-written additive log-odds score for 'story reaches 20 points'."""
import lib

net = lib.Net([16], act="relu")
score = {}  # unit -> contribution to log-odds(popular) per unit of activation
u = 0


def raw_hinge(col, thr, weight, text):
    """unit = relu(raw - thr), in raw units of the column."""
    global u
    lib.hinge(net, 0, u, col, thr, scale=lib.per_raw(col, 1.0))
    net.describe(0, u, text)
    score[u] = weight
    u += 1


def onehot(level, weight, text):
    global u
    net.W[0][u, lib.feat(f"link_kind={level}")] = 1.0
    net.describe(0, u, text)
    score[u] = weight
    u += 1


# Title / post-type flags (unit = 0 or 1)
raw_hinge("is_show_hn", 0, -1.3, "Show HN: most stall below 20 points")
raw_hinge("is_ask_hn", 0, +0.1, "Ask HN: about average once at 3 points")
raw_hinge("title_has_year_or_pdf_tag", 0, +0.9, "(year)/[pdf] tag: curated classic or paper, does well")
raw_hinge("title_has_number", 0, +0.3, "number in title: slightly positive")
raw_hinge("title_has_question", 0, -0.3, "question mark in title: slightly negative")

# Link kind
onehot("video", -0.6, "video link: rarely takes off")
onehot("big_news", +0.2, "big news site: slightly positive")

# github link that is NOT a Show HN: relu(github - show_hn)
net.W[0][u, lib.feat("link_kind=github")] = 1.0
net.W[0][u, lib.feat("is_show_hn")] = -lib.per_raw("is_show_hn", 1.0)
net.b[0][u] = lib.z("is_show_hn", 0) * lib.per_raw("is_show_hn", 1.0)
net.describe(0, u, "github repo shared by a third party (not Show HN): positive")
score[u] = +0.3
u += 1

# Posting hour: night penalty fades between 05 and 10 UTC, mild decline after 19 UTC
DAY = 1.0
raw_hinge("utc_hour", 5, +DAY / 5, "hours after 05 UTC: start of the daytime ramp")
raw_hinge("utc_hour", 10, -DAY / 5, "hours after 10 UTC: ends the ramp (plateau)")
raw_hinge("utc_hour", 19, -0.08, "hours after 19 UTC: mild evening decline")

# Weekend step: ramp from Friday (4) to Saturday (5), then flat
raw_hinge("weekday_mon0", 4, +0.25, "days after Friday: weekend, less competition")
raw_hinge("weekday_mon0", 5, -0.25, "days after Saturday: flattens the weekend step")

# Read-out: split the log-odds symmetrically over the two logits
for k, w in score.items():
    net.W[1][1, k] = w / 2
    net.W[1][0, k] = -w / 2
BASE = -1.7  # weekday night, ordinary link, not Show HN
net.b[1][1] = BASE / 2
net.b[1][0] = -BASE / 2
net.save()
