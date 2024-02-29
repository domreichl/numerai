import numpy as np
import pandas as pd
from pathlib import Path
from numerapi import NumerAPI


def download_data(data_files: list) -> None:
    napi = NumerAPI()
    for file in data_files:
        napi.download_dataset(file)


def load_train_data(
    data_dir: Path, features: list[str], targets: list[str]
) -> pd.DataFrame:
    df, _ = split_train_test(load_full_data(data_dir, features, targets))
    return df


def load_test_data(
    data_dir: Path, features: list[str], targets: list[str]
) -> pd.DataFrame:
    _, df = split_train_test(load_full_data(data_dir, features, targets))
    return df


def load_full_data(
    data_dir: Path, features: list[str], targets: list[str]
) -> pd.DataFrame:
    df = pd.concat(
        [
            pd.read_parquet(
                data_dir / fn, columns=["era", "data_type"] + features + targets
            )
            for fn in ["train_int8.parquet", "validation_int8.parquet"]
        ]
    )
    df = df[df["data_type"] != "test"]  # test targets are NaNs
    del df["data_type"]
    df = impute_missing(df)
    df = df.join(load_numerai_meta_model(data_dir)).reset_index()
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        nans = df[df[col].isna()]
        if len(nans) > 0:
            if col.startswith("target"):
                mode = float(df[col].mode().iloc[0])
                print(f"Imputing {len(nans)} NaNs in {col} with {mode} (mode)")
                df[col] = df[col].fillna(mode)
            else:
                raise Exception(f"{col} contains NaNs")
    return df


def save_latest_eras(data_dir: Path, n_eras: int = 10) -> None:
    val = pd.read_parquet(data_dir / "validation_int8.parquet")
    val = val[val["data_type"] != "test"]
    val = val[val["era"].isin(val["era"].unique()[-n_eras:])]
    val = val.join(load_numerai_meta_model(data_dir)).reset_index()
    val.drop(columns=["data_type"]).to_parquet(data_dir / "latest_eras.parquet")


def load_numerai_meta_model(data_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "meta_model.parquet")["numerai_meta_model"]


def load_live_data(data_dir: Path, features: list[str]) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "live_int8.parquet", columns=features)


def split_df_into_bins(df: pd.DataFrame, n_bins: int) -> list[pd.DataFrame]:
    # bins = np.array_split(df["era"].unique(), n_bins)
    # for i, bin in enumerate(bins):
    #     print(f"BIN{i}: {bin.min()}, {bin.max()}")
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
    y = df[
        ["id", "era", "numerai_meta_model"]
        + [col for col in df.columns if col.startswith("target")]
    ]
    return x, y
