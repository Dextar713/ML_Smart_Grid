VAL_YEARS = [2022, 2023, 2024]
TEST_YEAR = 2025          # don't score this until the final model


def local_year(df):
    return df.index.tz_convert("Europe/Berlin").year


def year_folds(df):
    """Yield (train, val): train is all years before the validation year."""
    year = local_year(df)
    for val_year in VAL_YEARS:
        yield df[year < val_year], df[year == val_year]