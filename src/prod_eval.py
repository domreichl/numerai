import os
import pandas as pd

from utils.config import Config
from utils.data import split_x_y
from utils.prediction import evaluate_predictions


cfg = Config()
assert cfg.feature_set == "all"
predict = pd.read_pickle(cfg.models_dir / "prod/20240203/WISIGERNO_AUTOENC.pkl")
x, y = split_x_y(
    pd.read_parquet(
        cfg.data_dir / "latest_eras.parquet",
        columns=["id", "era", "numerai_meta_model"] + cfg.features + cfg.targets,
    )
)
y.rename(columns={"target_cyrus_v4_20": "target"}, inplace=True)
y["prediction"] = predict(x)["prediction"]
metrics = evaluate_predictions(y)
print(metrics)
