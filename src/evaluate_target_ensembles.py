import mlflow
import pandas as pd

from utils.config import Config
from utils.data import get_era_range
from utils.mlflow_utils import get_or_create_experiment, get_tags
from utils.prediction import evaluate_predictions


cfg = Config()
# ensembles = {
#     "main_target": ["cyrus"],
#     "top3_targets": ["xerxes", "caroline", "echo"],
#     "top4_targets": ["cyrus", "xerxes", "caroline", "echo"],
#     "all_targets": cfg.all_target_names,
# }
# for excluded in cfg.all_target_names:
#     ensembles[f"except_{excluded}"] = [t for t in cfg.all_target_names if t != excluded]

# ensembles = {}
# top6_targets = [
#     "delta",
#     "caroline",
#     "xerxes",
#     "alpha",
#     "rowan",
#     "charlie",
# ]
# for excluded in top6_targets:
#     ensembles[f"top6_except_{excluded}"] = [t for t in top6_targets if t != excluded]

ensembles = {
    "top4_targets_new": [
        "xerxes",
        "alpha",
        "rowan",
        "charlie",
    ]
}

preds = pd.read_csv(cfg.base_dir / "y_pred.csv")
tags = get_tags(cfg, {"test_eras": get_era_range(preds)})

mlflow.set_experiment(experiment_id=get_or_create_experiment("target_ensembling"))

for name, te in ensembles.items():
    print(f"Evaluating ensemble '{name}'")
    with mlflow.start_run(run_name=name, tags=tags):
        mlflow.log_params(cfg.hparams)
        pred_cols = []
        for col in preds.columns:
            if col.startswith(f"pred_{cfg.model_type}_") and col.split("_")[-1] in te:
                pred_cols.append(col)
        mlflow.log_param("n_targets", len(pred_cols))
        ensemble = preds.groupby("era")[pred_cols].rank(pct=True).mean(axis=1)
        metrics = evaluate_predictions(preds.assign(prediction=ensemble))
        print(f"\nFinal metrics: {metrics}")
        mlflow.log_metrics(metrics)
