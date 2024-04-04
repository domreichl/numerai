import pandas as pd

from utils.config import Config
from utils.prediction import evaluate_predictions


results = []
cfg = Config()
ensembles = {
    "main_target": ["cyrus"],
    # "top3_targets": ["xerxes", "caroline", "echo"],
    # "top4_targets": ["cyrus", "xerxes", "caroline", "echo"],
    # "all_targets    ": cfg.target_names,
}
# for target in cfg.target_names:
#     ensembles[f"except_{target}"] = [t for t in cfg.target_names if t != "target"]

# for algorithm in ["lightgbm"]:  # , "catboost"]:
#     current_results = []
#     preds = pd.read_csv(
#         cfg.models_dir / f"base/{cfg.feature_set}/y_pred_{algorithm}.csv"
#     )
#     eras = f"{str(preds['era'].min()).zfill(4)}-{str(preds['era'].max()).zfill(4)}"
#     pred_cols = [
#         col
#         for col in preds.columns
#         if col.startswith("lgb")
#         or col.startswith("xgb")
#         or col.startswith("cb")
#         or col.startswith("hgb")
#     ]
#     for name, ensemble in ensembles.items():
#         ensemble_cols = [col for col in pred_cols if col.split("_")[-1] in ensemble]

#         # all predictions at once
#         preds["prediction"] = (
#             preds.groupby("era")[ensemble_cols].rank(pct=True).mean(axis=1)
#         )
#         metrics = evaluate_predictions(preds)
#         current_results.append(
#             metrics.assign(ensemble=name, ensemble_method="all_at_once")
#         )

#         # ensemble first over bins, then over targets
#         for i, tn in enumerate(ensemble):
#             cols = [col for col in ensemble_cols if tn in col]
#             print("bins_first", i, tn, cols)
#             if i == 0:
#                 ensembled = (
#                     preds.groupby("era")[cols]
#                     .rank(pct=True)
#                     .mean(axis=1)
#                     .reset_index(name=i)
#                 )
#             else:
#                 ensembled[i] = preds.groupby("era")[cols].rank(pct=True).mean(axis=1)
#         ensembled = pd.merge(ensembled, preds.reset_index(), on="index")[
#             ["era"] + list(range(len(ensemble)))
#         ]
#         preds["prediction"] = ensembled.groupby("era").rank(pct=True).mean(axis=1)
#         metrics = evaluate_predictions(preds)
#         current_results.append(
#             metrics.assign(ensemble=name, ensemble_method="bins_first")
#         )

#         # ensemble first over targets, then over bins
#         for i in range(cfg.era_bins):
#             cols = [col for col in ensemble_cols if str(i) in col]
#             print("targets_first", i, cols)
#             if i == 0:
#                 ensembled = (
#                     preds.groupby("era")[cols]
#                     .rank(pct=True)
#                     .mean(axis=1)
#                     .reset_index(name=i)
#                 )
#             else:
#                 ensembled[i] = preds.groupby("era")[cols].rank(pct=True).mean(axis=1)
#         ensembled = pd.merge(ensembled, preds.reset_index(), on="index")[
#             ["era"] + list(range(cfg.era_bins))
#         ]
#         preds["prediction"] = ensembled.groupby("era").rank(pct=True).mean(axis=1)
#         metrics = evaluate_predictions(preds)
#         current_results.append(
#             metrics.assign(ensemble=name, ensemble_method="targets_first")
#         )
#     results.append(
#         pd.concat(current_results).assign(
#             features=cfg.feature_set, algorithm=algorithm, eras=eras
#         )
#     )

preds = pd.read_csv(cfg.models_dir / f"base/{cfg.feature_set}/y_pred.csv")
eras = f"{str(preds['era'].min()).zfill(4)}-{str(preds['era'].max()).zfill(4)}"

benchmark_cols = ["era", "v43_lgbm_cyrus20"]
benchmark = pd.read_parquet(
    cfg.data_dir / "validation_benchmark_models.parquet", columns=benchmark_cols
)
preds["prediction"] = benchmark[
    (benchmark["era"] >= eras.split("-")[0]) & (benchmark["era"] <= eras.split("-")[1])
][benchmark_cols[1]].reset_index(drop=True)
metrics = pd.DataFrame(evaluate_predictions(preds), index=[0]).assign(
    ensemble=benchmark_cols[1], ensemble_method="none"
)
results.append(metrics.assign(features="benchmark", eras=eras))

results = pd.concat(results).assign(
    era_bins=1,  # cfg.era_bins,
    selected_bins="-",  # .join([str(idx) for idx in cfg.selected_bins_idx]),
    data_version=cfg.data_version,
)
outfile = cfg.results_dir / "evaluationNEW.csv"
if outfile.exists():
    results = pd.concat([pd.read_csv(outfile), results])
results.to_csv(outfile, index=False)
