"""
Feature building for the load forecast. Decisions come from analysis/eda.ipynb:

- calendar: German local time; weekday, Saturday, Sunday and holiday have different daily profiles
- temperature: load falls as it warms and flattens around 13-16 degC -> heating degrees, base 15 degC
- apparent_temperature and wind_speed_100m are almost identical to temperature_2m and wind_speed_10m

Self-test:  uv run analysis/scripts/features.py
"""
import sys
from pathlib import Path

import holidays
import pandas as pd

TZ = "Europe/Berlin"
HDD_BASE = 15.0
DROP_COLS = ["apparent_temperature", "wind_speed_100m"]
DAY_TYPES = ["Weekday", "Saturday", "Sunday", "Holiday"]


def add_calendar_features(df):
    """Calendar columns in German local time for a frame with a UTC DatetimeIndex.
    Holidays are nationwide only."""
    df = df.copy()
    local = df.index.tz_convert(TZ)
    day = local.normalize().tz_localize(None)
    de_holidays = holidays.country_holidays("DE", years=range(local.year.min(), local.year.max() + 1))

    df["hour"] = local.hour
    df["dayofweek"] = local.dayofweek
    df["month"] = local.month
    df["is_weekend"] = local.dayofweek >= 5
    df["is_holiday"] = day.isin(pd.to_datetime(list(de_holidays)))
    df["off_day"] = df["is_weekend"] | df["is_holiday"]

    day_type = pd.Series("Weekday", index=df.index)
    day_type[local.dayofweek == 5] = "Saturday"
    day_type[local.dayofweek == 6] = "Sunday"
    day_type[df["is_holiday"]] = "Holiday"
    df["day_type"] = pd.Categorical(day_type, categories=DAY_TYPES)
    return df


def add_heating_degrees(df, col="temperature_2m", base=HDD_BASE):
    """Heating degrees max(0, base - T) from the hourly temperature and from the local-day mean."""
    df = df.copy()
    day = df.index.tz_convert(TZ).normalize()
    daily_temp = df[col].groupby(day).transform("mean")
    df["hdd"] = (base - df[col]).clip(lower=0)
    df["hdd_day"] = (base - daily_temp).clip(lower=0)
    return df


def drop_redundant(df, cols=DROP_COLS):
    return df.drop(columns=[c for c in cols if c in df.columns])


def build_features(df):
    df = drop_redundant(df)
    df = add_calendar_features(df)
    return add_heating_degrees(df)


def self_test():
    root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
    sys.path.insert(0, str(root / "processing" / "scripts"))
    from merge import load_merged

    df = build_features(load_merged())
    eda = df[df.index.tz_convert(TZ).year <= 2023]
    print(df.shape)
    print(df[["hour", "dayofweek", "month", "is_weekend", "is_holiday", "off_day", "day_type", "hdd", "hdd_day"]].head(3))
    print(int(eda["is_holiday"].sum() / 24), "holiday days in 2021-2023")
    print((eda.groupby("day_type", observed=True)["Total_Load_MW"].mean() / 1000).round(1))


if __name__ == "__main__":
    self_test()
