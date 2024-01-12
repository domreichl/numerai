import json
import numpy as np
import pandas as pd
from pathlib import Path
from numerapi import NumerAPI


def download_data(data_files: list) -> None:
    napi = NumerAPI()
    for file in data_files:
        napi.download_dataset(file)


def load_data(set_type: str, data_dir: Path, features: str) -> list[pd.DataFrame]:
    feature_set = get_feature_set(data_dir, features)
    columns = ["era", "target", "data_type"] + feature_set
    match set_type:
        case "train":
            df, _ = split_train_test(load_full_data(data_dir, columns))
        case "test":
            _, df = split_train_test(load_full_data(data_dir, columns))
        case "full":
            df = load_full_data(data_dir, columns)
        case "val_test":
            df = pd.read_parquet(data_dir / "validation_int8.parquet", columns=columns)
            df = df[df["data_type"] == "test"]
            del df["target"]  # test targets are NaNs
        case "live":
            df = pd.read_parquet(data_dir / "live_int8.parquet", columns=columns)
            df.drop(columns=["era", "target"], inplace=True)
    return df.drop(columns=["data_type"])


def get_feature_set(data_dir: Path, features: str) -> list:
    with open(data_dir / "features.json") as feature_file:
        feature_metadata = json.load(feature_file)
    feature_set = feature_metadata["feature_sets"][features]
    return feature_set


def load_full_data(data_dir: Path, columns: list) -> pd.DataFrame:
    df = pd.concat(
        [
            pd.read_parquet(data_dir / fn, columns=columns)
            for fn in ["train_int8.parquet", "validation_int8.parquet"]
        ]
    )
    df = df[df["data_type"] != "test"]  # test targets are NaNs
    verify_completeness(df)
    df = df.join(load_numerai_meta_model(data_dir)).reset_index()
    return df


def load_numerai_meta_model(data_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "meta_model.parquet")["numerai_meta_model"]


def verify_completeness(df: pd.DataFrame) -> None:
    incomplete_eras = []
    for col in df.columns:
        nans = df[df[col].isna()]
        if len(nans) > 0:
            incomplete_eras.extend(nans["era"].unique())
    assert len(incomplete_eras) == 0


def split_df_into_bins(df: pd.DataFrame, n_bins: int) -> list[pd.DataFrame]:
    return [
        df[df["era"].isin(era_bin)]
        for era_bin in np.array_split(df["era"].unique(), n_bins)
    ]


def split_train_test(df: pd.DataFrame, eras_to_embargo: int = 4) -> tuple:
    eras = list(df["era"].unique())
    split = int(len(eras) * 0.9)
    train = df[df["era"].isin(eras[:split])]
    test = df[df["era"].isin(eras[split + eras_to_embargo :])]
    return train, test


def split_x_y(df: pd.DataFrame) -> tuple:
    x = df[[col for col in df.columns if col.startswith("feature")]]
    y = df[["id", "era", "target", "numerai_meta_model"]]
    return x, y
