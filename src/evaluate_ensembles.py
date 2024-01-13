import joblib
import pandas as pd

from utils.config import Config
from utils.data import load_data, split_x_y
from utils.prediction import (
    load_predictions,
    process_predictions,
    ensemble_predictions,
    postprocess_predictions,
    evaluate_predictions,
)


cfg = Config()
predictions = load_predictions(cfg.base_dir / "test_predictions.csv")
x_test = process_predictions(predictions, impute_missing=True).drop(columns="target")
_, y_test = split_x_y(load_data("test", cfg.data_dir, cfg.features))

y_base = ensemble_predictions(predictions, y_test)
y_linear = postprocess_predictions(
    list(joblib.load(cfg.meta_dir / "linear_regression.joblib").predict(x_test)), y_test
)
y_xgb = postprocess_predictions(
    list(joblib.load(cfg.meta_dir / "xgbr.joblib").predict(x_test)), y_test
)

results = pd.concat(
    [
        evaluate_predictions(y).assign(model=name)
        for y, name in zip(
            [y_base, y_linear, y_xgb], ["BaseEnsemble", "LinearEnsemble", "XGBEnsemble"]
        )
    ]
).assign(features=cfg.features, era_bins=cfg.era_bins, data_version=cfg.data_version)

if cfg.eval_file_path.exists():
    results = pd.concat([pd.read_csv(cfg.eval_file_path), results])
results.to_csv(cfg.eval_file_path, index=False)
