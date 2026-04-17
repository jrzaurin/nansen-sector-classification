import pandas as pd

from sector_classifier.config import TEST_SIZE


def split_data(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_df = df.sample(frac=test_size, random_state=seed)
    train_df = df.drop(index=test_df.index)
    return train_df, test_df
