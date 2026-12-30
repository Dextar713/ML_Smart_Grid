from pathlib import Path 
import pandas as pd

COUNTRY = "DE"
START_DATE = "20210101"
END_DATE = "20260101"
VAL_YEARS = [2022, 2023, 2024]
TEST_YEAR = 2025          # don't score this until the final model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MERGED_PATH = PROJECT_ROOT / "data" / "merged" / f"merged_hourly_{COUNTRY}_{START_DATE}_{END_DATE}.csv"


def local_year(df):
    return df.index.tz_convert("Europe/Berlin").year

def year_folds(df):
    """Yield (train, val): train is all years before the validation year."""
    year = local_year(df)
    for val_year in VAL_YEARS:
        yield df[year < val_year], df[year == val_year]


def load_merged(path):
    """Read a saved merged CSV back with a UTC DatetimeIndex named 'time'."""
    df = pd.read_csv(path, index_col="time", float_precision="round_trip")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def last_week_baseline(df):
    """Return the last week of the dataset as a baseline for predictions."""
    
    pred = df["Total_Load_MW"].shift(168)       # same hour last week, computed on the full series

    rows = []
    for i, (train, val) in enumerate(year_folds(df), 1):
        y = val["Total_Load_MW"]
        error = (y - pred.loc[val.index]).abs()
        rows.append({"fold": i, "val_year": y.index[-1].year,
                    "MAE_MW": error.mean(), "MAPE_%": (error / y).mean() * 100})

    results = pd.DataFrame(rows)
    print(results.round(2))
    print(results[["MAE_MW", "MAPE_%"]].mean().round(2))
    return results


def self_test():
    """Run a self-test of the module."""
    df = load_merged(MERGED_PATH)
    print(df.head(2))
    results = last_week_baseline(df)


if __name__ == "__main__":
    self_test()