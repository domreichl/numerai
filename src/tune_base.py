import mlflow
from sklearn.model_selection import ParameterGrid

from models.boosting import fit_predict_boosting_model
from utils.config import Config
from utils.data import get_tuning_data, get_era_range
from utils.mlflow_utils import get_or_create_experiment, get_tags
from utils.prediction import evaluate_predictions


RUN_NAME = "some_run"
HPARAMS = {
    "lightgbm": {
        "n_estimators": [15000],
        "max_depth": [5],
        "num_leaves": [21],
        "learning_rate": [0.01],
        "colsample_bytree": [0.1],
        "min_child_samples": [200],
    },
    "catboost": {
        "iterations": [50, 100, 200],
        "depth": [5, 7],
        "learning_rate": [0.05, 0.1, 0.5],
    },
    "hgboost": {
        "max_iter": [50, 100, 200],
        "max_depth": [5, 7],
        "max_leaf_nodes": [21, 31],
    },
    "xgboost": {
        "max_iter": [50, 100, 200],
        "max_depth": [5, 7],
        "max_leaf_nodes": [21, 31],
    },
}

cfg = Config()
x_train, y_train, x_test, y_test = get_tuning_data(cfg)
tags = get_tags(
    cfg,
    {
        "train_eras": get_era_range(y_train),
        "test_eras": get_era_range(y_test),
    },
)

mlflow.set_experiment(experiment_id=get_or_create_experiment("tuning_base"))

with mlflow.start_run(run_name=RUN_NAME, tags=tags):
    for model_type, hparams in HPARAMS.items():
        for grid in ParameterGrid(hparams):
            with mlflow.start_run(
                run_name=f"{RUN_NAME}_{model_type}",
                tags={**tags, "model_type": model_type},
                nested=True,
            ):
                mlflow.log_params(grid)
                preds = fit_predict_boosting_model(
                    model_type, grid, x_train, y_train["target"], x_test
                )
                metrics = evaluate_predictions(y_test.assign(prediction=preds))
                mlflow.log_metrics(metrics)
