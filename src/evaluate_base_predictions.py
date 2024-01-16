import pandas as pd
from numerai_tools.scoring import numerai_corr

from utils.config import Config
from utils.prediction import load_predictions, process_predictions


cfg = Config()

df = process_predictions(load_predictions(cfg.base_dir / "val_predictions.csv"))

corrs = [
    numerai_corr(
        df[[f"pred_{i}"]].dropna(), df[[f"pred_{i}", "target"]].dropna()["target"]
    )
    for i in range(cfg.era_bins - 1)
]
results = pd.concat(corrs).reset_index()
results.columns = ["base_model", "CORR"]
results["base_model"] = results["base_model"].str.replace("pred", "lgb")
results["era_bins"] = cfg.era_bins
results

if cfg.pred_eval_file_path.exists():
    results = pd.concat([pd.read_csv(cfg.pred_eval_file_path), results])
results.to_csv(cfg.pred_eval_file_path, index=False)
