"""build.py — hand-written circuit: (ordinary site AND descriptive title AND US-daytime) + small priors."""
import lib

net = lib.Net([6, 2], act="relu")
W0, b0, W1, b1, W2, b2 = net.W[0], net.b[0], net.W[1], net.b[1], net.W[2], net.b[2]


def raw_hinge(u, col, thr, width):
    """unit u = relu((x - thr) / width) in raw units of the column."""
    lib.hinge(net, 0, u, col, thr, scale=lib.per_raw(col, 1.0 / width))


# --- layer 1: detectors -------------------------------------------------------------------
W0[0, lib.feat("link_kind=other_site")] = 1.0
net.describe(0, 0, "link is an ordinary external site (0/1)")

# title-length ramp: 0 at <=7 words, 1 at >=12 words  (= u1 - u2)
raw_hinge(1, "title_words", 7, 5)
raw_hinge(2, "title_words", 12, 5)
net.describe(0, 1, "title longer than 7 words (rises 1 per 5 words)")
net.describe(0, 2, "title longer than 12 words (subtracted: caps the ramp at 1)")

# hour ramp: 0 at <=11 UTC, 1 at >=15 UTC  (= u3 - u4)
raw_hinge(3, "utc_hour", 11, 4)
raw_hinge(4, "utc_hour", 15, 4)
net.describe(0, 3, "posted after 11 UTC (rises 1 per 4 h)")
net.describe(0, 4, "posted after 15 UTC (subtracted: caps the ramp at 1)")

# small additive priors, in logit units per raw unit; offset +3 keeps the relu always active
OFFSET = 3.0
PRIORS = {
    "is_show_hn": -0.3,                 # most Show HNs stall at a few points
    "is_ask_hn": -0.2,
    "title_has_number": -0.2,
    "title_has_question": -0.2,
    "title_has_year_or_pdf_tag": 0.3,   # classics / papers tend to do well on HN
}
b0[5] = OFFSET
for col, slope in PRIORS.items():
    W0[5, lib.feat(col)] = lib.per_raw(col, slope)
    b0[5] += slope * lib.raw(col, 0.0)  # undo the z-score centring
W0[5, lib.feat("link_kind=big_news")] = -0.5      # news stories are duplicated and crowded
W0[5, lib.feat("link_kind=github")] = -0.2
W0[5, lib.feat("link_kind=blog_platform")] = -0.2
net.describe(0, 5, "3 + small priors (Show/Ask HN, number, question, year/pdf tag, link kind)")

# --- layer 2: AND + pass-through ----------------------------------------------------------
W1[0, [0, 1, 2, 3, 4]] = [1, 1, -1, 1, -1]
b1[0] = -2.0
net.describe(1, 0, "ordinary site AND descriptive title AND US-daytime/evening hour (0..1)")
W1[1, 5] = 1.0
net.describe(1, 1, "pass-through of the prior score")

# --- read-out: logit(popular) - logit(not) = -1.4 + 2.2*AND + priors -----------------------
BASE, GAIN = -1.4, 2.2
W2[1] = [GAIN / 2, 0.5]
W2[0] = [-GAIN / 2, -0.5]
b2[1] = (BASE - OFFSET) / 2
b2[0] = -(BASE - OFFSET) / 2

net.save()
