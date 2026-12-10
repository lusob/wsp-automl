"""Benchmark datasets (sklearn built-ins + OpenML), each with the short description a user would write."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    task: str
    description: str


def _openml(data_id: int) -> tuple[pd.DataFrame, pd.Series]:
    import sklearn.datasets._openml as _om
    from sklearn.datasets import fetch_openml

    _om._OPENML_PREFIX = "https://openml.org/"  # api./www. hosts now return HTML or 301 for the JSON API
    d = fetch_openml(data_id=data_id, as_frame=True, data_home=str(DATA), parser="auto")
    return d.data, d.target


def load(name: str) -> Dataset:
    from sklearn import datasets as skd

    if name in ("rain_tomorrow", "pm25_tomorrow"):  # post-cutoff data, see fresh.py
        from fresh import load_fresh
        X, y, desc = load_fresh(name)
        return Dataset(name, X, y, "classification", desc)
    from fresh_more import TARGETS as _MORE
    if name in _MORE:  # more post-cutoff tasks, see fresh_more.py
        from fresh_more import load_more
        X, y, desc = load_more(name)
        return Dataset(name, X, y, "classification", desc)
    if name == "iris":
        d = skd.load_iris(as_frame=True)
        return Dataset(name, d.data, d.target.map(dict(enumerate(d.target_names))), "classification",
                       "Classify iris flowers into species (setosa, versicolor, virginica) from sepal and petal measurements in cm.")
    if name == "wine":
        d = skd.load_wine(as_frame=True)
        return Dataset(name, d.data, d.target.map(lambda k: f"cultivar_{k}"), "classification",
                       "Classify Italian wines into one of three grape cultivars from 13 chemical measurements "
                       "(alcohol, malic acid, ash, flavanoids, color intensity, proline, ...).")
    if name == "breast_cancer":
        d = skd.load_breast_cancer(as_frame=True)
        return Dataset(name, d.data, d.target.map(dict(enumerate(d.target_names))), "classification",
                       "Diagnose breast tumours as malignant or benign from 30 features of cell nuclei measured on digitised "
                       "fine-needle aspirate images (mean, standard error and worst value of radius, texture, concavity, ...).")
    if name == "diabetes_reg":
        d = skd.load_diabetes(as_frame=True, scaled=False)
        return Dataset(name, d.data, d.target, "regression",
                       "Predict a quantitative measure of diabetes disease progression one year after baseline from age, sex, "
                       "BMI, average blood pressure and six blood serum measurements (s1 total cholesterol, s2 LDL, s3 HDL, "
                       "s4 total/HDL ratio, s5 log of serum triglycerides, s6 blood sugar).")
    if name == "pima":
        X, y = _openml(37)
        return Dataset(name, X, y.astype(str), "classification",
                       "Predict whether a Pima Indian woman (age >= 21) tests positive for diabetes from diagnostic measurements: "
                       "pregnancies (preg), plasma glucose 2h after an oral glucose tolerance test (plas), diastolic blood "
                       "pressure mm Hg (pres), triceps skin fold mm (skin), 2-hour serum insulin (insu), BMI (mass), diabetes "
                       "pedigree function (pedi) and age. Zeros in plas/pres/skin/insu/mass are really missing values.")
    if name == "blood":
        X, y = _openml(1464)
        X = X.rename(columns={"V1": "recency_months", "V2": "frequency_donations", "V3": "monetary_cc_blood",
                              "V4": "time_months_since_first"})
        y = y.astype(str).map({"1": "no_donation", "2": "donated"})
        return Dataset(name, X, y, "classification",
                       "Blood transfusion service in Taiwan: predict whether a past donor donated blood in March 2007. "
                       "Features: months since last donation, total number of donations, total blood donated in c.c. "
                       "(= 250 x donations), months since first donation.")
    if name == "credit_g":
        X, y = _openml(31)
        return Dataset(name, X, y.astype(str), "classification",
                       "German credit data: classify loan applicants as good or bad credit risks from checking account status, "
                       "credit duration (months), credit history, purpose, amount, savings, employment length, instalment rate, "
                       "personal status, other debtors, residence, property, age, other plans, housing, existing credits, job, "
                       "dependents, telephone and foreign worker.")
    if name == "banknote":
        X, y = _openml(1462)
        X = X.rename(columns={"V1": "variance", "V2": "skewness", "V3": "curtosis", "V4": "entropy"})
        y = y.astype(str).map({"1": "genuine", "2": "forged"})
        return Dataset(name, X, y, "classification",
                       "Decide whether a banknote is genuine or forged from four statistics (variance, skewness, curtosis, "
                       "entropy) of the wavelet-transformed image of the note.")
    if name == "concrete":
        X, y = _openml(4353)
        if y is None or (hasattr(y, "isna") and y.isna().all()):
            y = X.iloc[:, -1]
            X = X.iloc[:, :-1]
        return Dataset(name, X, y.astype(float), "regression",
                       "Predict concrete compressive strength (MPa) from the mixture: cement, blast furnace slag, fly ash, "
                       "water, superplasticizer, coarse and fine aggregate (kg per m3) and age in days.")
    raise KeyError(name)


def anonymize(ds: Dataset) -> Dataset:
    """Same numbers, no semantics: columns f1..fn, opaque class labels, no description."""
    X = ds.X.copy()
    X.columns = [f"f{i + 1}" for i in range(X.shape[1])]
    for c in X.columns:
        if X[c].dtype.kind not in "iuf":
            codes = {v: f"L{j}" for j, v in enumerate(sorted(X[c].astype(str).unique()))}
            X[c] = X[c].astype(str).map(codes)
    y = ds.y
    if ds.task == "classification":
        codes = {v: f"c{j}" for j, v in enumerate(sorted(y.astype(str).unique()))}
        y = y.astype(str).map(codes)
    return Dataset(ds.name + "_anon", X, y, ds.task, "Predict the target from the features. No other information is available.")


def blind(ds: Dataset, seed: int = 12345) -> Dataset:
    """Harder anonymisation: shuffled columns named f1..fn, each numeric column passed through a random affine map
    (random scale and sign, large random offset), opaque category and class codes, no description. The z-scored
    inputs are identical up to sign, so baselines are unaffected, but the raw numbers are no longer recognisable."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(ds.X.shape[1])
    X = ds.X.iloc[:, order].copy()
    X.columns = [f"f{i + 1}" for i in range(X.shape[1])]
    for c in X.columns:
        if X[c].dtype.kind in "iuf":
            v = X[c].astype(float)
            sd = float(v.std()) or 1.0
            a = rng.uniform(0.2, 5.0) * rng.choice([-1, 1]) / sd
            b = rng.uniform(-50, 50)
            X[c] = (a * v + b).round(4)
        else:
            levels = sorted(X[c].astype(str).unique())
            codes = {v: f"L{j}" for j, v in enumerate(rng.permutation(levels))}
            X[c] = X[c].astype(str).map(codes)
    y = ds.y
    if ds.task == "classification":
        labels = sorted(y.astype(str).unique())
        codes = {v: f"c{j}" for j, v in enumerate(rng.permutation(labels))}
        y = y.astype(str).map(codes)
    else:
        y = (y - y.mean()) / y.std() * 10 + 50
    return Dataset(ds.name + "_blind", X, y, ds.task, "Predict the target from the features. No other information is available.")


def split(ds: Dataset, seed: int, n_train: int | None = None, test_frac: float = 0.3):
    """Stratified split. With n_train: that many training rows, everything else is test."""
    from sklearn.model_selection import train_test_split

    strat = ds.y if ds.task == "classification" else None
    if n_train is None:
        Xtr, Xte, ytr, yte = train_test_split(ds.X, ds.y, test_size=test_frac, random_state=seed, stratify=strat)
    else:
        Xtr, Xte, ytr, yte = train_test_split(ds.X, ds.y, train_size=n_train, random_state=seed, stratify=strat)
    return (Xtr.reset_index(drop=True), Xte.reset_index(drop=True),
            ytr.reset_index(drop=True), yte.reset_index(drop=True))


ALL = ["iris", "wine", "breast_cancer", "pima", "blood", "credit_g", "banknote", "concrete", "diabetes_reg"]

if __name__ == "__main__":
    for n in ALL:
        d = load(n)
        print(f"{n:14s} {d.task:15s} rows={len(d.X):5d} cols={d.X.shape[1]:3d} "
              f"{'classes=' + str(d.y.nunique()) if d.task == 'classification' else ''} "
              f"nan={int(d.X.isna().sum().sum())}")
        np.asarray(d.y)
