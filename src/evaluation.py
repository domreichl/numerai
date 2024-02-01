import pandas as pd

from utils.config import Config
from utils.prediction import evaluate_predictions


autoenc = False
results = []
cfg = Config()
if autoenc:
    preds = pd.read_csv(cfg.models_dir / f"base/autoenc/y_pred.csv")
else:
    preds = pd.read_csv(cfg.base_dir / f"y_pred.csv")
pred_cols = [col for col in preds.columns if col.startswith("lgb")]
ensembles = {
    "main_target": ["cyrus"],
    "top3_targets": ["xerxes", "caroline", "echo"],
    "top4_targets": ["cyrus", "xerxes", "caroline", "echo"],
}

for name, ensemble in ensembles.items():
    ensemble_cols = [col for col in pred_cols if col.split("_")[-1] in ensemble]

    # all predictions at once
    preds["prediction"] = (
        preds.groupby("era")[ensemble_cols].rank(pct=True).mean(axis=1)
    )
    metrics = evaluate_predictions(preds)
    results.append(metrics.assign(ensemble=name, ensemble_method="all_at_once"))

    # ensemble first over bins, then over targets
    for i, tn in enumerate(ensemble):
        cols = [col for col in ensemble_cols if tn in col]
        print("bins_first", i, tn, cols)
        if i == 0:
            ensembled = (
                preds.groupby("era")[cols]
                .rank(pct=True)
                .mean(axis=1)
                .reset_index(name=i)
            )
        else:
            ensembled[i] = preds.groupby("era")[cols].rank(pct=True).mean(axis=1)
    ensembled = pd.merge(ensembled, preds.reset_index(), on="index")[
        ["era"] + list(range(len(ensemble)))
    ]
    preds["prediction"] = ensembled.groupby("era").rank(pct=True).mean(axis=1)
    metrics = evaluate_predictions(preds)
    results.append(metrics.assign(ensemble=name, ensemble_method="bins_first"))

    # ensemble first over targets, then over bins
    for i in range(cfg.era_bins):
        cols = [col for col in ensemble_cols if str(i) in col]
        print("targets_first", i, cols)
        if i == 0:
            ensembled = (
                preds.groupby("era")[cols]
                .rank(pct=True)
                .mean(axis=1)
                .reset_index(name=i)
            )
        else:
            ensembled[i] = preds.groupby("era")[cols].rank(pct=True).mean(axis=1)
    ensembled = pd.merge(ensembled, preds.reset_index(), on="index")[
        ["era"] + list(range(cfg.era_bins))
    ]
    preds["prediction"] = ensembled.groupby("era").rank(pct=True).mean(axis=1)
    metrics = evaluate_predictions(preds)
    results.append(metrics.assign(ensemble=name, ensemble_method="targets_first"))

results = pd.concat(results).assign(
    features=cfg.feature_set, era_bins=cfg.era_bins, data_version=cfg.data_version
)
results.to_csv(cfg.results_dir / "evaluation.csv", index=False)
