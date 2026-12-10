import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    show = df["is_show_hn"].fillna(0).astype(float)
    ask = df["is_ask_hn"].fillna(0).astype(float)
    kind = df["link_kind"].fillna("other_site").astype(str)
    words = pd.to_numeric(df["title_words"], errors="coerce")
    has_num = df["title_has_number"].fillna(0).astype(float)
    has_q = df["title_has_question"].fillna(0).astype(float)
    tag = df["title_has_year_or_pdf_tag"].fillna(0).astype(float)
    hour = pd.to_numeric(df["utc_hour"], errors="coerce")
    wd = pd.to_numeric(df["weekday_mon0"], errors="coerce")

    # ---- popular ----
    out["popular__show_hn"] = (show == 1).astype(int)
    out["popular__github_or_paper"] = kind.isin(["github", "paper"]).astype(int)
    out["popular__blog_platform"] = (kind == "blog_platform").astype(int)
    out["popular__us_morning_peak"] = (hour.between(13, 18)).astype(int)
    out["popular__weekday"] = (wd.between(0, 4)).astype(int)
    out["popular__mid_length_title"] = (words.between(6, 13)).astype(int)
    out["popular__ask_with_question"] = ((ask == 1) & (has_q == 1)).astype(int)
    out["popular__big_news_site"] = (kind == "big_news").astype(int) | kind.str.contains("news").astype(int)

    # ---- not ----
    out["not__generic_other_site"] = ((kind == "other_site") & (show == 0) & (ask == 0)).astype(int)
    out["not__video"] = (kind == "video").astype(int)
    out["not__late_evening_utc"] = (hour.between(20, 23)).astype(int)
    out["not__weekend"] = (wd >= 5).astype(int)
    out["not__ask_no_question"] = ((ask == 1) & (has_q == 0)).astype(int)
    out["not__very_short_title"] = (words <= 4).astype(int)
    out["not__very_long_title"] = (words >= 14).astype(int)
    out["not__year_or_pdf_tag_other"] = ((tag == 1) & (kind == "other_site")).astype(int)

    return out
