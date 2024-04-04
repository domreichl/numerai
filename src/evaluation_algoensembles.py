import pandas as pd

from utils.config import Config
from utils.prediction import evaluate_predictions


results = []
cfg = Config()
ensembles = {
    "main_target": ["cyrus"],
    "top3_targets": ["xerxes", "caroline", "echo"],
    "top4_targets": ["cyrus", "xerxes", "caroline", "echo"],
}

name = "main_target"  # _targets"
ensemble = ensembles[name]

algo_ensemble = ["lightgbm", "catboost"]  # "xgboost", "hgboost"]
algo_tokens = ["lgb", "cb"]  # "xgb", "hgb"]

preds_lst = []
for algo, token in zip(algo_ensemble, algo_tokens):
    current_results = []
    preds = pd.read_csv(cfg.models_dir / f"base/shatteredx/y_pred_{algo}.csv")
    eras = f"{str(preds['era'].min()).zfill(4)}-{str(preds['era'].max()).zfill(4)}"
    pred_cols = [col.lstrip(token) for col in preds.columns if col.startswith(token)]
    preds.columns = list(preds.columns[:4]) + pred_cols
    preds_lst.append(preds)

preds = pd.merge(
    preds_lst[0], preds_lst[1], on=["id", "era", "numerai_meta_model", "target"]
)
ensemble_cols = [col for col in preds.columns[4:] if col.split("_")[1] in ensemble]

# all predictions at once
preds["prediction"] = preds.groupby("era")[ensemble_cols].rank(pct=True).mean(axis=1)
metrics = evaluate_predictions(preds)
current_results.append(metrics.assign(ensemble=name, ensemble_method="all_at_once"))

# ensemble first over bins, then over targets
for i, tn in enumerate(ensemble):
    cols = [col for col in ensemble_cols if tn in col]
    print("bins_first", i, tn, cols)
    if i == 0:
        ensembled = (
            preds.groupby("era")[cols].rank(pct=True).mean(axis=1).reset_index(name=i)
        )
    else:
        ensembled[i] = preds.groupby("era")[cols].rank(pct=True).mean(axis=1)
ensembled = pd.merge(ensembled, preds.reset_index(), on="index")[
    ["era"] + list(range(len(ensemble)))
]
preds["prediction"] = ensembled.groupby("era").rank(pct=True).mean(axis=1)
metrics = evaluate_predictions(preds)
current_results.append(metrics.assign(ensemble=name, ensemble_method="bins_first"))

# ensemble first over targets, then over bins
for i in range(cfg.era_bins):
    cols = [col for col in ensemble_cols if str(i) in col]
    print("targets_first", i, cols)
    if i == 0:
        ensembled = (
            preds.groupby("era")[cols].rank(pct=True).mean(axis=1).reset_index(name=i)
        )
    else:
        ensembled[i] = preds.groupby("era")[cols].rank(pct=True).mean(axis=1)
ensembled = pd.merge(ensembled, preds.reset_index(), on="index")[
    ["era"] + list(range(cfg.era_bins))
]
preds["prediction"] = ensembled.groupby("era").rank(pct=True).mean(axis=1)
metrics = evaluate_predictions(preds)
current_results.append(metrics.assign(ensemble=name, ensemble_method="targets_first"))

results = pd.concat(current_results).assign(
    features="shatteredx_" + "+".join(algo_tokens),
    eras=eras,
    era_bins=cfg.era_bins,
    selected_bins="-".join([str(idx) for idx in cfg.selected_bins_idx]),
    data_version=cfg.data_version,
)

outfile = cfg.results_dir / "evaluation_algoensembles.csv"
if outfile.exists():
    results = pd.concat([pd.read_csv(outfile), results])
results.to_csv(outfile, index=False)
