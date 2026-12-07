"""One call that reproduces the project's data preparation exactly.

Same steps as notebook 01: drop rows with no target, 80/20 split (random_state=42),
then the 180-minute rule and invalid-value cleaning applied to each part.
"""
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    TARGET, add_target, build_features, drop_bad_rows, fix_invalid_values, load_raw,
)

MAX_MINUTES = 180
RAW_PATH = "data/historical_data.csv"


def prepare_data(path: str = RAW_PATH):
    """Return X_train, y_train, X_test, y_test (un-encoded 17-feature tables)."""
    df = add_target(load_raw(path)).dropna(subset=[TARGET])
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)
    train_df = fix_invalid_values(drop_bad_rows(train_df, MAX_MINUTES))
    test_df = fix_invalid_values(drop_bad_rows(test_df, MAX_MINUTES))
    return (build_features(train_df), train_df[TARGET],
            build_features(test_df), test_df[TARGET])
