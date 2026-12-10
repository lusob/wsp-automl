"""build.py — hand-written additive log-odds circuit for 'HN story reaches 20 points'."""
import numpy as np
import lib

net = lib.Net([12], act="relu")
score = {}  # hidden unit -> contribution to log-odds(popular)


def flag(u, name, w, text):
    """Unit = 1 when a 0/1 numeric column is 1, else 0."""
    lib.hinge(net, 0, u, name, 0.0, scale=lib.per_raw(name, 1.0))
    net.describe(0, u, text)
    score[u] = w


def level(u, name, w, text):
    """Unit = the one-hot input itself."""
    net.W[0][u, lib.feat(name)] = 1.0
    net.describe(0, u, text)
    score[u] = w


# Timing: less competition at the weekend and in the US evening/night
lib.hinge(net, 0, 0, "weekday_mon0", 4, scale=lib.per_raw("weekday_mon0", 1.0))
net.describe(0, 0, "weekend ramp: Mon-Fri 0, Sat 1, Sun 2")
score[0] = 0.65
lib.hinge(net, 0, 1, "utc_hour", 6, scale=lib.per_raw("utc_hour", 1 / 6), above=False)
net.describe(0, 1, "quiet hours: 1 at 00 UTC falling to 0 at 06 UTC")
score[1] = 0.3

# Title / post type
flag(2, "title_has_year_or_pdf_tag", 1.3, "(year)/[pdf] tag: vetted classic or paper")
flag(3, "is_show_hn", -0.6, "Show HN: most stall at a few points")
flag(4, "is_ask_hn", 0.2, "Ask HN: offsets part of the text-post penalty")
flag(5, "title_has_question", -0.3, "question in title")
flag(6, "title_has_number", -0.1, "number in title (nearly neutral)")

# Link kind, relative to other_site (= 0)
level(7, "link_kind=big_news", -0.4, "big news site: many duplicate submissions")
level(8, "link_kind=github", -0.4, "github link")
level(9, "link_kind=text_post", -0.4, "text post")
level(10, "link_kind=blog_platform", -0.5, "blog platform (medium/substack...)")
level(11, "link_kind=video", -0.9, "video: rarely upvoted")

# Read-out: split the log-odds symmetrically over the two logits
for u, w in score.items():
    net.W[1][0, u] = -w / 2
    net.W[1][1, u] = w / 2
base = -1.15  # weekday, daytime, ordinary site: ~24% popular
net.b[1][:] = [-base / 2, base / 2]

net.save()
