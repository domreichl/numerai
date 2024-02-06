import pandas as pd

from utils.config import Config
from utils.data import split_x_y
from utils.prediction import evaluate_predictions


metrics = []
cfg = Config(feature_set="all")
x, y = split_x_y(
    pd.read_parquet(
        cfg.data_dir / "latest_eras.parquet",
        columns=["id", "era", "numerai_meta_model"] + cfg.features + cfg.targets,
    )
)
y.rename(columns={"target_cyrus_v4_20": "target"}, inplace=True)
for model in ["20240203/WISIGERNO_AUTOENC.pkl", "20240206/WISIGERNO_SHX_TE4.pkl"]:
    predict = pd.read_pickle(cfg.models_dir / f"prod/{model}")
    y["prediction"] = predict(x)["prediction"]
    metrics.append(evaluate_predictions(y).assign(model=model))
metrics = pd.concat(metrics, ignore_index=True)
metrics = metrics[["model", "corr_mean", "corr_sharpe", "mmc_mean", "mmc_sharpe"]]
print(metrics)
