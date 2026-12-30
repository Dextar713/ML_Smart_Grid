"""
Clean the raw CSVs from extraction/extract.py and save them to data/clean/ (same file names).

    uv run processing/scripts/clean.py              # existing files are only checked, never replaced
    uv run processing/scripts/clean.py --overwrite  # replace files whose content differs
"""
import argparse
from pathlib import Path

import pandas as pd

from common import CLEAN_PATHS, RAW_PATHS, save_csv

MIN_READINGS_PER_HOUR = 2      # of 4 quarter-hours; fewer -> that hour is NaN
MAX_NAN_PCT = 10


def read_csv_utc(path):
    """Read a CSV with a 'time' column into a DataFrame with UTC-aware timestamps."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run extraction/extract.py first.")
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def to_hourly(df, min_readings=MIN_READINGS_PER_HOUR):
    """
    15-minute frame (with a UTC 'time' column) -> hourly frame indexed by hour start.
    Each value is the mean of the available readings in that hour; hours with fewer
    than `min_readings` valid readings are NaN. Every hour between the first and last
    timestamp is present in the result.
    """
    r = df.set_index("time").resample("1h")
    return r.mean().where(r.count() >= min_readings)


def fill_after_last_value(df, col="Nuclear_MW"):
    """NaN after the last reported value -> 0 MW (Germany closed its last nuclear plant in 2023)."""
    df = df.copy()
    last = df[col].last_valid_index()
    if last is not None:
        after = df.index > last
        df.loc[after, col] = 0.0
        print(f"  {col}: {int(after.sum())} NaN hours after {last:%Y-%m-%d %H:%M} set to 0")
    return df


def drop_sparse_columns(df, max_nan_pct=MAX_NAN_PCT):
    nan_pct = df.isna().mean() * 100
    sparse = nan_pct[nan_pct > max_nan_pct]
    for col, pct in sparse.items():
        print(f"  dropped column {col}: {pct:.1f}% NaN (limit {max_nan_pct}%)")
    return df.drop(columns=sparse.index)


def align_preceding_hour(weather, cols=("shortwave_radiation", "precipitation")):
    """Long-format weather (columns 'time' and 'location', any index): move the preceding-hour
    columns from the END-of-hour label to the START-of-hour label. Value at t+1h becomes the
    value at t, separately for each location. Row order and column order are kept."""
    for needed in ("time", "location"):
        if needed not in weather.columns:
            raise ValueError(f"Column '{needed}' is required")
    cols = [c for c in cols if c in weather.columns]

    out = weather.copy()
    out["time"] = pd.to_datetime(out["time"], utc=True)
    if out.duplicated(["time", "location"]).any():
        raise ValueError("Duplicated (time, location) rows - remove duplicates first.")

    nxt = out[["time", "location"] + cols].copy()
    nxt["time"] = nxt["time"] - pd.Timedelta(hours=1)
    out = out.drop(columns=cols).merge(nxt, on=["time", "location"], how="left")
    return out[list(weather.columns)]


def clean_grid_load(raw):
    hourly = to_hourly(raw)
    print(f"  resampled to {len(hourly):,} hourly rows, {int(hourly['Total_Load_MW'].isna().sum())} NaN hours")
    return hourly


def clean_generation(raw):
    hourly = to_hourly(raw)
    hourly = fill_after_last_value(hourly, "Nuclear_MW")
    return drop_sparse_columns(hourly)


def clean_weather(raw):
    return align_preceding_hour(raw).set_index("time")


CLEANERS = {
    "grid_load": clean_grid_load,
    "generation": clean_generation,
    "weather": clean_weather,
}


def clean_all():
    """Clean every raw dataset. Returns {name: clean DataFrame indexed by UTC 'time'}."""
    clean = {}
    for name, cleaner in CLEANERS.items():
        print(f"[{name}] {RAW_PATHS[name].name}")
        clean[name] = cleaner(read_csv_utc(RAW_PATHS[name]))
    return clean


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="replace clean files whose content differs")
    args = parser.parse_args()

    for name, df in clean_all().items():
        save_csv(df, CLEAN_PATHS[name], overwrite=args.overwrite)


if __name__ == "__main__":
    main()
