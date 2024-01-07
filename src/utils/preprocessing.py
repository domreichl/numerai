import json
import numpy as np
import pandas as pd
from pathlib import Path


def process_predictions(results_dir: Path) -> pd.DataFrame:
    preds = pd.read_csv(
        results_dir / "base/predictions.csv",
        sep=";",
        usecols=["id", "target", "prediction", "base_idx"],
    )
    df = (
        preds[preds["base_idx"] == 0]
        .rename(columns={"prediction": f"pred_0"})
        .drop(columns="base_idx")
    )
    for i in range(1, preds["base_idx"].max() + 1):
        df = pd.merge(
            df,
            preds[preds["base_idx"] == i]
            .rename(columns={"prediction": f"pred_{i}"})
            .drop(columns="base_idx"),
            on=["id", "target"],
            how="outer",
        )
    df.set_index("id", inplace=True)
    for col in df.columns[1:]:
        df[col].fillna(df.drop(columns=["target", col]).mean(axis=1), inplace=True)
    return df


def load_data(
    set_type: str, data_dir: Path, feature_set_size: str
) -> list[pd.DataFrame]:
    with open(data_dir / "features.json") as feature_file:
        feature_metadata = json.load(feature_file)
    feature_set = feature_metadata["feature_sets"][feature_set_size]
    columns = ["era", "target", "data_type"] + feature_set
    match set_type:
        case "full":
            df = pd.concat(
                [
                    pd.read_parquet(data_dir / fn, columns=columns)
                    for fn in ["train_int8.parquet", "validation_int8.parquet"]
                ]
            )
            df = df[df["data_type"] != "test"]  # test targets are NaNs
            verify_completeness(df)
            df = df.join(
                pd.read_parquet(data_dir / "meta_model.parquet")["numerai_meta_model"]
            ).reset_index()
        case "test":
            df = pd.read_parquet(data_dir / "validation_int8.parquet", columns=columns)
            df = df[df["data_type"] == "test"]
            del df["target"]  # test targets are NaNs
        case "live":
            df = pd.read_parquet(data_dir / "live_int8.parquet", columns=columns)
            df.drop(columns=["era", "target"], inplace=True)
    return df.drop(columns=["data_type"])


def verify_completeness(df: pd.DataFrame) -> None:
    incomplete_eras = []
    for col in df.columns:
        nans = df[df[col].isna()]
        if len(nans) > 0:
            incomplete_eras.extend(nans["era"].unique())
    assert len(incomplete_eras) == 0


def split_train_test(df: pd.DataFrame, eras_to_embargo: int = 4) -> tuple:
    eras = list(df["era"].unique())
    era_split = int(len(eras) * 0.8)
    train = df[df["era"].isin(eras[:era_split])]
    test = df[df["era"].isin(eras[era_split + eras_to_embargo :])]
    x_train, y_train = split_x_y(train)
    x_test, y_test = split_x_y(test)
    return x_train, y_train, x_test, y_test


def split_x_y(df: pd.DataFrame) -> tuple:
    x = df[[col for col in df.columns if col.startswith("feature")]]
    y = df[["id", "era", "target", "numerai_meta_model"]]
    return x, y
