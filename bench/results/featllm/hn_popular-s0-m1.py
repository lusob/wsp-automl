import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lk = df["link_kind"].fillna("")
    hour = df["utc_hour"]
    wd = df["weekday_mon0"]
    words = df["title_words"]

    # popular evidence
    out["popular__other_site"] = (lk == "other_site").astype(int)
    out["popular__late_night_utc"] = (hour.isin([21, 22, 23, 0, 1, 2, 3])).astype(int)
    out["popular__weekend"] = (wd >= 5).astype(int)
    out["popular__no_number_short"] = ((df["title_has_number"] == 0) & (words <= 4)).astype(int)
    out["popular__year_or_pdf_tag"] = (df["title_has_year_or_pdf_tag"] == 1).astype(int)
    out["popular__plain_article"] = ((df["is_show_hn"] == 0) & (df["is_ask_hn"] == 0)
                                     & (df["title_has_question"] == 0) & (lk == "other_site")).astype(int)
    out["popular__medium_title"] = ((words >= 8) & (words <= 12)).astype(int)

    # not evidence
    out["not__show_hn"] = (df["is_show_hn"] == 1).astype(int)
    out["not__ask_hn"] = (df["is_ask_hn"] == 1).astype(int)
    out["not__has_question"] = (df["title_has_question"] == 1).astype(int)
    out["not__weak_link_kind"] = (lk.isin(["video", "text_post", "blog_platform", "big_news"])).astype(int)
    out["not__github"] = (lk == "github").astype(int)
    out["not__long_title"] = (words >= 13).astype(int)
    out["not__us_workday_afternoon"] = (hour.between(14, 20) & (wd <= 4)).astype(int)
    out["not__eu_morning"] = (hour.between(4, 11)).astype(int)
    return out
