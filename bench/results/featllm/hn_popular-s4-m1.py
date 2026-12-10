import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    show = df["is_show_hn"].fillna(0) == 1
    ask = df["is_ask_hn"].fillna(0) == 1
    lk = df["link_kind"].fillna("")
    tw = df["title_words"]
    num = df["title_has_number"].fillna(0) == 1
    q = df["title_has_question"].fillna(0) == 1
    tag = df["title_has_year_or_pdf_tag"].fillna(0) == 1
    hr = df["utc_hour"]
    wd = df["weekday_mon0"]

    plain = (~show) & (~ask)

    # popular rules
    out["popular__short_title_other_site"] = (plain & (lk == "other_site") & tw.between(5, 9)).astype(int)
    out["popular__us_morning_hours"] = (hr.between(10, 17)).astype(int)
    out["popular__midweek_or_friday"] = (wd.isin([2, 4])).astype(int)
    out["popular__no_question_no_tag"] = (plain & ~q & ~tag).astype(int)
    out["popular__big_news_site"] = (lk == "big_news").astype(int)
    out["popular__concise_title"] = (tw.between(6, 8) & ~q).astype(int)

    # not rules
    out["not__show_hn"] = show.astype(int)
    out["not__ask_hn"] = ask.astype(int)
    out["not__question_title"] = q.astype(int)
    out["not__long_title"] = (tw >= 12).astype(int)
    out["not__late_night_utc"] = ((hr >= 20) | (hr <= 3)).astype(int)
    out["not__weekend"] = (wd >= 5).astype(int)
    out["not__weak_link_kind"] = (lk.isin(["blog_platform", "video", "text_post", "arxiv_paper", "github"])).astype(int)
    out["not__very_short_title"] = (tw <= 4).astype(int)

    return out
