import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lk = df["link_kind"].fillna("other_site").astype(str)
    tw = pd.to_numeric(df["title_words"], errors="coerce")
    hr = pd.to_numeric(df["utc_hour"], errors="coerce")
    wd = pd.to_numeric(df["weekday_mon0"], errors="coerce")
    show = pd.to_numeric(df["is_show_hn"], errors="coerce").fillna(0)
    ask = pd.to_numeric(df["is_ask_hn"], errors="coerce").fillna(0)
    num = pd.to_numeric(df["title_has_number"], errors="coerce").fillna(0)
    q = pd.to_numeric(df["title_has_question"], errors="coerce").fillna(0)
    tag = pd.to_numeric(df["title_has_year_or_pdf_tag"], errors="coerce").fillna(0)

    # Evidence for popular
    out["popular__show_hn"] = (show == 1).astype(int)
    out["popular__github_or_paper"] = lk.isin(["github", "paper"]).astype(int)
    out["popular__blog_platform"] = (lk == "blog_platform").astype(int)
    out["popular__us_morning_peak"] = hr.between(13, 17).fillna(False).astype(int)
    out["popular__weekday_midweek"] = wd.between(1, 3).fillna(False).astype(int)
    out["popular__ask_hn_question"] = ((ask == 1) & (q == 1)).astype(int)
    out["popular__concise_title"] = tw.between(3, 6).fillna(False).astype(int)

    # Evidence for not popular
    out["not__late_us_evening"] = hr.between(20, 23).fillna(False).astype(int)
    out["not__weekend"] = wd.isin([5, 6]).fillna(False).astype(int)
    out["not__video"] = (lk == "video").astype(int)
    out["not__generic_other_site"] = ((lk == "other_site") & (show == 0)).astype(int)
    out["not__long_title"] = (tw >= 12).fillna(False).astype(int)
    out["not__year_or_pdf_tag"] = (tag == 1).astype(int)
    out["not__ask_hn_no_question"] = ((ask == 1) & (q == 0)).astype(int)
    out["not__number_long_title"] = ((num == 1) & (tw >= 10)).fillna(False).astype(int)
    return out
