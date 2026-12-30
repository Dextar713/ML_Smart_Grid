"""
Merge the clean CSVs from data/clean/ into one hourly table in data/merged/.

    uv run processing/scripts/merge.py              # an existing file is only checked, never replaced
    uv run processing/scripts/merge.py --overwrite  # replace it if the content differs

NOTE: the merged table holds the ACTUAL generation of the same hour as the load. For model
features use lagged generation only.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import CLEAN_PATHS, MERGED_PATH, save_csv


def read_clean_csv_utc(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run processing/scripts/clean.py first.")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "time"
    return df


def average_weather(weather, weights=None, locations=None):
    """
    Average the long-format weather (columns: time, location, <variables>) over locations.

    Parameters
    - weather   : cleaned weather DataFrame ('time' column or index, plus 'location').
    - weights   : optional {location: weight}. Default = every location counts equally.
                  Must contain every location that is used.
    - locations : optional list of locations to use (default: all).

    A location with a NaN in some hour is simply left out of that hour's average (the
    weights of the others are re-normalised), so one missing location does not create
    a NaN in the result.

    Returns a DataFrame indexed by UTC 'time' with one column per weather variable.
    """
    df = weather.reset_index() if "time" not in weather.columns else weather.copy()

    if locations is not None:
        unknown = set(locations) - set(df["location"].unique())
        if unknown:
            raise ValueError(f"Unknown locations: {sorted(unknown)}")
        df = df[df["location"].isin(locations)]

    used = sorted(df["location"].unique())
    if weights is None:
        weights = {loc: 1.0 for loc in used}
    missing = [loc for loc in used if loc not in weights]
    if missing:
        raise ValueError(f"No weight given for locations: {missing}")

    w = df["location"].map(weights).astype(float)
    variables = [c for c in df.columns if c not in ("time", "location")]
    t = df["time"]

    out = {}
    for v in variables:
        x = df[v]
        weighted_sum = (x * w).groupby(t).sum()                    # NaN values are skipped
        weight_sum = w.where(x.notna(), 0.0).groupby(t).sum()      # weights of the locations that have a value
        out[v] = weighted_sum / weight_sum.where(weight_sum > 0)   # no value at all -> NaN
    result = pd.DataFrame(out)
    result.index.name = "time"
    print(f"Averaged {len(variables)} weather variables over {len(used)} locations "
          f"({'weighted' if weights and len(set(weights.values())) > 1 else 'equal weights'}) "
          f"-> {len(result):,} hourly rows")
    return result


def merge_datasets(load, weather, generation):
    """Join load (target), weather and generation on their shared UTC hourly index."""
    frames = {"load": load, "weather": weather, "generation": generation}

    for name, df in frames.items():
        if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
            raise ValueError(f"{name}: index must be a timezone-aware DatetimeIndex (UTC)")
        if df.index.has_duplicates:
            raise ValueError(f"{name}: duplicated timestamps")

    # inner join = keep only the hours present in all three (load first, so the target is column 1)
    merged = load.join(weather, how="inner").join(generation, how="inner").sort_index()

    for name, df in frames.items():
        print(f"{name:<10} {len(df):>7,} rows -> {len(merged):,} merged ({len(df) - len(merged):,} dropped)")
    nan = merged.isna().sum()
    print("NaN left:", nan[nan > 0].to_dict() or "none")
    return merged


def fill_merged(merged, generation_cols):
    """Interpolate short gaps in generation and drop the last hour (no aligned precipitation/radiation)."""
    merged_clean = merged.copy()
    merged_clean[generation_cols] = merged_clean[generation_cols].interpolate(method="time", limit_area="inside")
    merged_clean = merged_clean.iloc[:-1]
    nan = merged_clean.isna().sum()
    print("NaN left:", nan[nan > 0].to_dict() or "none")
    return merged_clean


def build_merged():
    load = read_clean_csv_utc(CLEAN_PATHS["grid_load"])
    generation = read_clean_csv_utc(CLEAN_PATHS["generation"])
    weather = average_weather(read_clean_csv_utc(CLEAN_PATHS["weather"]))
    merged = merge_datasets(load, weather, generation)
    return fill_merged(merged, generation.columns)


def check_merged(df):
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("index must be a timezone-aware DatetimeIndex")
    df = df.tz_convert("UTC") if str(df.index.tz) != "UTC" else df.copy()
    df.index.name = "time"
    if df.isna().any().any():
        raise ValueError(f"{int(df.isna().sum().sum())} NaN left - fix them before saving")
    if df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError("index must be unique and sorted")
    if not (df.index.to_series().diff().dropna() == pd.Timedelta("1h")).all():
        raise ValueError("index is not continuous hourly (missing hours)")
    return df


def save_merged(df, path=MERGED_PATH, overwrite=False):
    """Check the merged hourly table, then save it as CSV (index is written as the 'time' column)."""
    df = check_merged(df)
    path = save_csv(df, path, overwrite=overwrite)
    pd.testing.assert_frame_equal(load_merged(path), df, check_freq=False)
    print(f"{df.shape[0]:,} rows x {df.shape[1]} columns "
          f"({df.index[0]:%Y-%m-%d %H:%M} to {df.index[-1]:%Y-%m-%d %H:%M} UTC)")
    return path


def load_merged(path=MERGED_PATH):
    """Read a saved merged CSV back with a UTC DatetimeIndex named 'time'."""
    df = pd.read_csv(path, index_col="time", float_precision="round_trip")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="replace the merged file if its content differs")
    args = parser.parse_args()

    save_merged(build_merged(), MERGED_PATH, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
