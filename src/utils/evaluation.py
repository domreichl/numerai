import cloudpickle
import pandas as pd
from pathlib import Path
from numerai_tools.scoring import numerai_corr, correlation_contribution

import lightgbm as lgb


def compute_metrics(
    y: pd.DataFrame, model_name: str, features: str, era_bins: int
) -> pd.DataFrame:
    metrics = pd.DataFrame(evaluate_predictions(y), index=[0]).assign(
        model=model_name, features=features, era_bins=era_bins
    )
    return metrics


def evaluate_predictions(y: pd.DataFrame) -> dict:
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
    return {
        "pred_std": float(y["prediction"].std()),
        "corr_mean": float(corr_mean),
        "corr_std": float(corr_std),
        "corr_sharpe": float(corr_mean / corr_std),
        "corr_max_drawdown": float(corr_max_drawdown),
        "mmc_mean": float(mmc_mean),
        "mmc_std": float(mmc_std),
        "mmc_sharpe": float(mmc_mean / mmc_std),
        "mmc_max_drawdown": float(mmc_max_drawdown),
    }


def postprocess_predictions(predictions: list, y: pd.DataFrame) -> pd.DataFrame:
    y = y.copy().reset_index(drop=True)
    y["prediction"] = predictions
    y["prediction"] = y.groupby("era")["prediction"].rank(pct=True)
    return y


def ensemble_predictions(predictions: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    y = y.copy().reset_index(drop=True)
    bins = list(range(predictions["base_idx"].nunique()))
    df = y.reset_index(drop=True).join(
        pd.DataFrame(
            {
                i: predictions[predictions["base_idx"] == i]["prediction"].values
                for i in bins
            }
        )
    )
    y["prediction"] = df.groupby("era")[bins].rank(pct=True).mean(axis=1)
    return y


def generate_predictions(features: pd.DataFrame, model_path: Path) -> pd.Series:
    if str(model_path).endswith(".txt"):
        model = lgb.Booster(model_file=model_path)
        predictions = pd.Series(model.predict(features), index=features.index)
    elif str(model_path).endswith(".pkl"):
        with open(model_path, "rb") as file:
            predict_fn = cloudpickle.load(file)
        predictions = predict_fn(features)
    return predictions


def create_submission(features: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    return generate_predictions(features, model_path).to_frame("prediction")
