"""build.py — hand-set additive log-odds score for "story reaches 20 points"."""
import lib

net = lib.Net([12], act="relu")
W0, b0, W1, b1 = net.W[0], net.b[0], net.W[1], net.b[1]


def readout(u, logodds):
    """Split a log-odds contribution symmetrically over the two logits."""
    W1[0, u] = -logodds / 2
    W1[1, u] = +logodds / 2


def flag(u, name, logodds, text):
    """Unit = raw 0/1 value of a binary column (undo the z-score) or a one-hot."""
    f = lib.spec["features"][lib.feat(name)]
    if f["kind"] == "numeric":
        W0[u, lib.feat(name)] = f["std"]
        b0[u] = f["mean"]
    else:
        W0[u, lib.feat(name)] = 1.0
    readout(u, logodds)
    net.describe(0, u, f"{text} (log-odds {logodds:+.2f})")


# Base rate: ~22% popular overall; most of the positives carry some bonus below.
BASE = -1.4
b1[0], b1[1] = -BASE / 2, BASE / 2

# Quiet hours: 1 for UTC hour <= 8, falling linearly to 0 at 12 (difference of two hinges).
QUIET = 0.8
per_hour = lib.per_raw("utc_hour", 1 / 4)
lib.hinge(net, 0, 0, "utc_hour", 12, scale=per_hour, above=False)
lib.hinge(net, 0, 1, "utc_hour", 8, scale=per_hour, above=False)
readout(0, QUIET)
readout(1, -QUIET)
net.describe(0, 0, "posted before 12 UTC, ramp: less competition for the front page")
net.describe(0, 1, "posted before 8 UTC, cancels unit 0's ramp so the bonus is flat overnight")

# Short titles: 0 at 7 words or more, 1 at 3 words.
lib.hinge(net, 0, 2, "title_words", 7, scale=lib.per_raw("title_words", 1 / 4), above=False)
readout(2, 0.3)
net.describe(0, 2, "short, punchy title (below 7 words) (log-odds +0.30 at 3 words)")

flag(3, "is_show_hn", 0.5, "Show HN")
flag(4, "is_ask_hn", 0.3, "Ask HN")
flag(5, "title_has_number", 0.4, "number in title")
flag(6, "title_has_year_or_pdf_tag", 0.4, "(year)/[pdf] tag: curated classic or paper")
flag(7, "link_kind=blog_platform", 0.4, "blog platform link")
flag(8, "link_kind=video", -0.7, "video link: rarely upvoted")
flag(9, "link_kind=github", 0.1, "github link")

# Weekend: 0 on Friday, 1 on Saturday, 2 on Sunday (fewer submissions).
lib.hinge(net, 0, 10, "weekday_mon0", 4, scale=lib.per_raw("weekday_mon0", 1), above=True)
readout(10, 0.1)
net.describe(0, 10, "weekend ramp (log-odds +0.10 Sat, +0.20 Sun)")

# A question mark outside Ask HN: raw question - raw ask, clipped at 0.
q = lib.spec["features"][lib.feat("title_has_question")]
a = lib.spec["features"][lib.feat("is_ask_hn")]
W0[11, lib.feat("title_has_question")] = q["std"]
W0[11, lib.feat("is_ask_hn")] = -a["std"]
b0[11] = q["mean"] - a["mean"]
readout(11, -0.2)
net.describe(0, 11, "question mark but not Ask HN: clickbait-ish headline (log-odds -0.20)")

net.save()
