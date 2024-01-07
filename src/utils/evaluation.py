import cloudpickle
import pandas as pd
from pathlib import Path
from numerai_tools.scoring import numerai_corr, correlation_contribution

import lightgbm as lgb


def evaluate_model(x: pd.DataFrame, y: pd.DataFrame, model_path: Path) -> dict:
    if str(model_path).endswith(".txt"):
        y["prediction"] = predict_txt_model(x, model_path)["prediction"]
    elif str(model_path).endswith(".pkl"):
        y["prediction"] = predict_pkl_model(x, model_path)["prediction"]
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
        "PRED STD": float(y["prediction"].std()),
        "CORR MEAN": float(corr_mean),
        "CORR STD": float(corr_std),
        "CORR SHARPE": float(corr_mean / corr_std),
        "CORR MAX DRAWDOWN": float(corr_max_drawdown),
        "MMC MEAN": float(mmc_mean),
        "MMC STD": float(mmc_std),
        "MMC SHARPE": float(mmc_mean / mmc_std),
        "MMC MAX DRAWDOWN": float(mmc_max_drawdown),
    }


def predict_txt_model(features: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    model = lgb.Booster(model_file=model_path)
    predictions = model.predict(features)
    predictions = pd.Series(predictions, index=features.index)
    return predictions.to_frame("prediction")


def predict_pkl_model(features: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    with open(model_path, "rb") as file:
        predict_fn = cloudpickle.load(file)
    predictions = predict_fn(features)
    return predictions
