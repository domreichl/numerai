import json
import numpy as np
import pandas as pd
from pathlib import Path


def load_predictions(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(
        csv_path, usecols=["id", "era", "target", "prediction", "base_idx"]
    )


def process_predictions(
    predictions: pd.DataFrame, impute_missing: bool
) -> pd.DataFrame:
    # create a prediction column per base_idx
    df = (
        predictions[predictions["base_idx"] == 0]
        .rename(columns={"prediction": f"pred_0"})
        .drop(columns="base_idx")
    )
    for i in range(1, predictions["base_idx"].max() + 1):
        df = pd.merge(
            df,
            predictions[predictions["base_idx"] == i]
            .rename(columns={"prediction": f"pred_{i}"})
            .drop(columns="base_idx"),
            on=["id", "era", "target"],
            how="outer",
        )
    df.set_index("id", inplace=True)

    # impute missing predictions (base model train eras) with means over other models' predictions
    pred_cols = [col for col in df.columns if col.startswith("pred")]
    if impute_missing:
        for col in pred_cols:
            df[col].fillna(df[pred_cols].drop(columns=[col]).mean(axis=1), inplace=True)

    # rank predictions to increase variance
    df = df.groupby("era")[pred_cols].rank(pct=True).assign(target=df["target"])

    return df


def load_data(set_type: str, data_dir: Path, features: str) -> list[pd.DataFrame]:
    with open(data_dir / "features.json") as feature_file:
        feature_metadata = json.load(feature_file)
    feature_set = feature_metadata["feature_sets"][features]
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
