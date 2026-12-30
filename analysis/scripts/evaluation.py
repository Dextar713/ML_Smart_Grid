"""
Time-based cross-validation and the seasonal naive baseline.

Folds are expanding windows over German local years: train on every year before the
validation year, validate on that year. 2025 is the test year and is never used here.

    fold 1: train 2021            -> validate 2022
    fold 2: train 2021-2022       -> validate 2023
    fold 3: train 2021-2023       -> validate 2024

Lag features must be built on the full series BEFORE splitting (the first hours of a
validation year need the end of the previous year), and every lag must be known at the
forecast cutoff: >= 24 h for a midnight cutoff, >= 36 h for a noon cutoff.

Self-test:  uv run analysis/scripts/evaluation.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from typing import Tuple


TZ = "Europe/Berlin"
TARGET = "Total_Load_MW"
VAL_YEARS = [2022, 2023, 2024]
TEST_YEAR = 2025
BASELINE_LAG = 168


def local_year(df):
    return df.index.tz_convert(TZ).year


def year_folds(df, val_years=VAL_YEARS):
    """Yield (val_year, train, val): train is every year before the validation year."""
    year = local_year(df)
    for val_year in val_years:
        if val_year >= TEST_YEAR:
            raise ValueError(f"{val_year} is the test year or later - not allowed as a validation year")
        yield val_year, df[year < val_year], df[year == val_year]


def test_split(df):
    """(train, test) for the final model only: train is every year before TEST_YEAR."""
    year = local_year(df)
    return df[year < TEST_YEAR], df[year == TEST_YEAR]


def last_week_baseline(df, target=TARGET, lag=BASELINE_LAG):
    """Same hour last week, computed on the full series so the first week of each year is covered."""
    return df[target].shift(lag).rename("baseline")


def scores(y, pred):
    error = (y - pred).abs()
    return {"MAE_MW": error.mean(), "MAPE_%": (error / y).mean() * 100}


def evaluate_baseline(df, target=TARGET, val_years=VAL_YEARS):
    baseline = last_week_baseline(df, target)
    rows = []
    for val_year, _, val in year_folds(df, val_years):
        rows.append({"val_year": val_year, **scores(val[target], baseline.loc[val.index])})
    return _with_mean(pd.DataFrame(rows))


def cross_validate(model, df, features, target=TARGET, val_years=VAL_YEARS) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Fit a fresh copy of `model` (anything with fit/predict, e.g. sklearn or LightGBM) on each
    training split and score it on the validation year, next to the last-week baseline.
    Training rows with NaN features (e.g. the first lagged hours) are dropped; validation
    rows must be complete. Returns (scores per fold, validation predictions).
    """
    features = list(features)
    if target in features:
        raise ValueError(f"target '{target}' is in the feature list")
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"unknown feature columns: {missing}")

    baseline = last_week_baseline(df, target)
    rows, preds = [], []
    for val_year, train, val in year_folds(df, val_years):
        train = train.dropna(subset=features + [target])
        if val[features].isna().any().any():
            raise ValueError(f"{val_year}: NaN in validation features")

        fitted = clone(model).fit(train[features], train[target])
        pred = pd.Series(fitted.predict(val[features]), index=val.index, name="prediction")
        preds.append(pred)

        y = val[target]
        model_scores = scores(y, pred)
        base_scores = scores(y, baseline.loc[val.index])
        rows.append({
            "val_year": val_year,
            "n_train": len(train),
            **model_scores,
            "baseline_MAE_MW": base_scores["MAE_MW"],
            "baseline_MAPE_%": base_scores["MAPE_%"],
            "skill": 1 - model_scores["MAE_MW"] / base_scores["MAE_MW"],
        })
    return _with_mean(pd.DataFrame(rows)), pd.concat(preds)


def _with_mean(results):
    mean = results.drop(columns=["val_year"]).mean().to_frame().T
    mean.insert(0, "val_year", "mean")
    return pd.concat([results, mean], ignore_index=True)


def self_test():
    from sklearn.ensemble import HistGradientBoostingRegressor

    root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
    sys.path.insert(0, str(root / "processing" / "scripts"))
    from features import build_features
    from merge import load_merged

    df = build_features(load_merged())

    for val_year, train, val in year_folds(df):
        print(f"{val_year}: train {train.index[0]:%Y-%m-%d %H:%M} -> {train.index[-1]:%Y-%m-%d %H:%M} UTC "
              f"({len(train):,} h), val {len(val):,} h")

    print("\nLast-week baseline")
    print(evaluate_baseline(df).round(2).to_string(index=False))

    features = ["hour", "dayofweek", "month", "is_holiday", "day_type", "hdd", "hdd_day", "temperature_2m"]
    model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=0)
    results, _ = cross_validate(model, df, features)
    print("\nCalendar + temperature only (no load lags), HistGradientBoosting")
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    self_test()
