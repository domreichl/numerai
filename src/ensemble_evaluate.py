import pandas as pd

from utils.config import Config
from utils.prediction import evaluate_predictions


results = []
cfg = Config()
preds = pd.read_csv(cfg.results_dir / f"ensemble_preds_{cfg.feature_set}.csv").rename(
    columns={"target_cyrus_v4_20": "target"}
)
eras = list(preds["era"].unique())
ensembles = {
    "main_target": ["cyrus"],
    "top3_targets": ["xerxes", "caroline", "echo"],
    "top4_targets": ["cyrus", "xerxes", "caroline", "echo"],
    "top5_targets": ["cyrus", "xerxes", "caroline", "echo", "sam"],
    "all_targets": cfg.target_names,
}

for name, ensemble in ensembles.items():
    cols = [f"ensemble_{tn}" for tn in ensemble]
    df = preds[["id", "era", "target", "numerai_meta_model"] + cols].copy()
    df["prediction"] = df.groupby("era")[cols].rank(pct=True).mean(axis=1)
    metrics = evaluate_predictions(df).assign(ensemble=name)
    results.append(metrics)

results = pd.concat(results).assign(
    features=cfg.feature_set, era_bins=cfg.era_bins, data_version=cfg.data_version
)
results.to_csv(cfg.results_dir / "evaluation.csv", index=False)
