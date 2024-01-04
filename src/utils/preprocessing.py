import json
import numpy as np
import pandas as pd


def load_data(
    data_dir: str, feature_set_size: str, era_bins: int
) -> list[pd.DataFrame]:
    with open(data_dir / "features.json") as feature_file:
        feature_metadata = json.load(feature_file)
    feature_set = feature_metadata["feature_sets"][feature_set_size]
    columns = ["era", "target", "data_type"] + feature_set
    df = pd.concat(
        [
            pd.read_parquet(data_dir / fn, columns=columns)
            for fn in ["train_int8.parquet", "validation_int8.parquet"]
        ]
    )
    df = df[df["data_type"] != "test"]  # test targets are NaNs
    del df["data_type"]
    verify_completeness(df)
    df = df.join(
        pd.read_parquet(data_dir / "meta_model.parquet")["numerai_meta_model"]
    ).reset_index()
    df = np.array_split(df, era_bins)
    return df


def verify_completeness(df: pd.DataFrame) -> None:
    incomplete_eras = []
    for col in df.columns:
        nans = df[df[col].isna()]
        if len(nans) > 0:
            incomplete_eras.extend(nans["era"].unique())
    assert len(incomplete_eras) == 0


def split_data(df: pd.DataFrame, eras_to_embargo: int = 4) -> tuple:
    eras = list(df["era"].unique())
    era_split = int(len(eras) * 0.8)
    train = df[df["era"].isin(eras[:era_split])]
    test = df[df["era"].isin(eras[era_split + eras_to_embargo :])]
    feature_cols = [col for col in df.columns if col.startswith("feature")]
    other_cols = ["id", "era", "target", "numerai_meta_model"]
    x_train = train[feature_cols]
    y_train = train[other_cols]
    x_test = test[feature_cols]
    y_test = test[other_cols]
    return x_train, y_train, x_test, y_test
