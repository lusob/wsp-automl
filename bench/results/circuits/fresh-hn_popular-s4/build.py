"""build.py — hand-written additive log-odds score for 'story reaches 20 points'."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
W0, b0 = net.W[0], net.b[0]
POP = np.zeros(8)  # contribution of each unit to log-odds(popular)


def flag(unit, name):
    """unit = raw 0/1 value of a z-scored binary column."""
    W0[unit, lib.feat(name)] = lib.per_raw(name, 1.0)
    b0[unit] = -lib.z(name, 0.0) * lib.per_raw(name, 1.0)


def ramp(unit, name, threshold, above=True):
    """unit = number of raw units above/below the threshold."""
    lib.hinge(net, 0, unit, name, threshold, scale=lib.per_raw(name, 1.0), above=above)


flag(0, "is_show_hn")
POP[0] = -1.2
net.describe(0, 0, "Show HN flag: mostly stalls at a few points")

flag(1, "is_ask_hn")
POP[1] = -0.5
net.describe(0, 1, "Ask HN flag: mildly negative (adds to text_post in unit 2)")

for level, w in {"github": 0.9, "blog_platform": 1.0, "video": 1.3,
                 "text_post": 0.8, "arxiv_paper": 0.9}.items():
    W0[2, lib.feat(f"link_kind={level}")] = w
POP[2] = -1.0
net.describe(0, 2, "niche link kind (github/blog platform/video/text/paper), weighted by how badly it does")

ramp(3, "title_words", 7.5)
POP[3] = -0.4
net.describe(0, 3, "words beyond 7.5: long titles do worse")

ramp(4, "title_words", 6.0, above=False)
POP[4] = -0.6
net.describe(0, 4, "words short of 6: very terse titles say too little")

flag(5, "title_has_question")
POP[5] = -1.2
net.describe(0, 5, "question mark in title: negative")

flag(6, "title_has_year_or_pdf_tag")
POP[6] = 0.3
net.describe(0, 6, "(year)/[pdf] tag: classic material, mildly positive (domain prior)")

ramp(7, "utc_hour", 17.0)
POP[7] = -0.25
net.describe(0, 7, "hours after 17 UTC: misses the US-morning/Europe audience")

# Split the log-odds symmetrically over the two logits.
net.W[1][1, :] = POP / 2
net.W[1][0, :] = -POP / 2
BASE = 0.5  # log-odds for a plain external link, 6-7 word title, before 17 UTC
net.b[1][1] = BASE / 2
net.b[1][0] = -BASE / 2

net.save()
