from pathlib import Path

COUNTRY = "DE"
START_DATE = "20210101"
END_DATE = "20260101"

PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
MERGED_DIR = DATA_DIR / "merged"

FILE_NAMES = {
    "grid_load": f"grid_load_{COUNTRY}_{START_DATE}_{END_DATE}.csv",
    "generation": f"generation_{COUNTRY}_LU_{START_DATE}_{END_DATE}.csv",
    "weather": f"weather_{COUNTRY}_{START_DATE}_{END_DATE}.csv",
}
RAW_PATHS = {name: DATA_DIR / file for name, file in FILE_NAMES.items()}
CLEAN_PATHS = {name: CLEAN_DIR / file for name, file in FILE_NAMES.items()}
MERGED_PATH = MERGED_DIR / f"merged_hourly_{COUNTRY}_{START_DATE}_{END_DATE}.csv"


def save_csv(df, path, overwrite=False):
    """
    Save df (index included) to path. An existing file with the same content is left
    untouched; an existing file with different content is only replaced if overwrite=True.
    """
    path = Path(path)
    if path.exists():
        if path.read_text().splitlines() == df.to_csv().splitlines():
            print(f"Unchanged: {path}")
            return path
        if not overwrite:
            raise FileExistsError(f"{path} exists and differs from the new data. "
                                  f"Use overwrite=True (--overwrite) to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"Saved: {path}")
    return path
