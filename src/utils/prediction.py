import cloudpickle
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from numerai_tools.scoring import numerai_corr, correlation_contribution


def process_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    # create a prediction column per base_idx
    df = (
        predictions[predictions["base_idx"] == 0]
        .rename(columns={"prediction": f"lgb_0"})
        .drop(columns="base_idx")
    )
    for i in range(1, predictions["base_idx"].max() + 1):
        df = pd.merge(
            df,
            predictions[predictions["base_idx"] == i]
            .rename(columns={"prediction": f"lgb_{i}"})
            .drop(columns="base_idx"),
            on=["id", "era", "target", "numerai_meta_model"],
            how="outer",
        )
    df.set_index("id", inplace=True)

    # rank predictions to increase variance
    pred_cols = [col for col in df.columns if col.startswith("lgb")]
    df = (
        df.groupby("era")[pred_cols]
        .rank(pct=True)
        .assign(
            target=df["target"],
            era=df["era"],
            numerai_meta_model=df["numerai_meta_model"],
        )
    )

    return df


def evaluate_predictions(y: pd.DataFrame) -> pd.DataFrame:
    per_era_corr = y.groupby("era").apply(
        lambda era: numerai_corr(era[["prediction"]], era["target"])
    )
    per_era_mmc = y.groupby("era").apply(
        lambda era: correlation_contribution(
            era[["prediction"]], era["numerai_meta_model"], era["target"]
        )
    )
    corr_mean = per_era_corr.mean().iloc[0]
    corr_std = per_era_corr.std().iloc[0]
    corr_max_drawdown = (
        (per_era_corr.cumsum().expanding(min_periods=1).max() - per_era_corr.cumsum())
        .max()
        .iloc[0]
    )
    mmc_mean = per_era_mmc.mean().iloc[0]
    mmc_std = per_era_mmc.std().iloc[0]
    mmc_max_drawdown = (
        (per_era_mmc.cumsum().expanding(min_periods=1).max() - per_era_mmc.cumsum())
        .max()
        .iloc[0]
    )
    metrics = {
        "pred_std": y["prediction"].std(),
        "corr_mean": corr_mean,
        "corr_std": corr_std,
        "corr_sharpe": corr_mean / corr_std,
        "corr_max_drawdown": corr_max_drawdown,
        "mmc_mean": mmc_mean,
        "mmc_std": mmc_std,
        "mmc_sharpe": mmc_mean / mmc_std,
        "mmc_max_drawdown": mmc_max_drawdown,
    }
    metrics = pd.DataFrame(
        {k: round(float(v), 5) for k, v in metrics.items()}, index=[0]
    )
    return metrics


def generate_predictions(features: pd.DataFrame, model_path: Path) -> pd.Series:
    if str(model_path).endswith(".txt"):
        model = lgb.Booster(model_file=model_path)
        predictions = pd.Series(model.predict(features), index=features.index)
    elif str(model_path).endswith(".pkl"):
        with open(model_path, "rb") as file:
            predict_fn = cloudpickle.load(file)
        predictions = predict_fn(features)
    return predictions
