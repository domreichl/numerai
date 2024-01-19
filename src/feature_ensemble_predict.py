import pandas as pd
from utils.config import Config


cfg = Config()
small = pd.read_csv(cfg.results_dir / "ensemble_preds_small.csv")
medium = pd.read_csv(cfg.results_dir / "ensemble_preds_medium.csv")
results = small[["id", "era", "target_cyrus_v4_20", "numerai_meta_model"]].copy()

for target_name in cfg.target_names:
    results[f"ensemble_{target_name}"] = (
        small[f"ensemble_{target_name}"] + medium[f"ensemble_{target_name}"]
    ) / 2

results.to_csv(cfg.results_dir / f"ensemble_preds_combined.csv")
