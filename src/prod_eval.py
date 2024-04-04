import os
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
for prod_dir in os.listdir(cfg.models_dir / "prod"):
    if int(prod_dir) < 20240329:
        continue
    for file in os.listdir(cfg.models_dir / "prod" / prod_dir):
        if file.endswith(".pkl"):
            model = f"{prod_dir}/{file}"
            print(f"Evaluating {model}")
            predict = pd.read_pickle(cfg.models_dir / f"prod/{model}")
            y["prediction"] = predict(x)["prediction"]
            metrics.append(
                pd.DataFrame(evaluate_predictions(y), index=[0]).assign(model=model)
            )
            print(metrics)
metrics = pd.concat(metrics, ignore_index=True)
metrics = metrics[
    ["model", "corr_mean", "corr_sharpe", "mmc_mean", "mmc_sharpe", "score"]
]
print(metrics)
