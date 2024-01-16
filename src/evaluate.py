import pandas as pd

from utils.config import Config
from utils.prediction import process_predictions, evaluate_predictions


cfg = Config()
y_pred = process_predictions(pd.read_csv(cfg.base_dir / "y_pred.csv"))
pred_cols = list(y_pred.columns)[: cfg.era_bins]
y_pred["ensemble"] = y_pred.groupby("era")[pred_cols].rank(pct=True).mean(axis=1)
pred_cols.append("ensemble")
results = pd.concat(
    [
        evaluate_predictions(
            y_pred.drop(columns=pred_cols).assign(prediction=y_pred[col])
        ).assign(model=col)
        for col in pred_cols
    ]
).assign(features=cfg.features, era_bins=cfg.era_bins, data_version=cfg.data_version)

if cfg.eval_file_path.exists():
    results = pd.concat([pd.read_csv(cfg.eval_file_path), results])
results.to_csv(cfg.eval_file_path, index=False)
