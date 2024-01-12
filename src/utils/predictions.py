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
