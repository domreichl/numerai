import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_test_data, split_x_y


cfg = Config()
x_test, y_test = split_x_y(load_test_data(cfg.data_dir, cfg.features, cfg.targets))
y_test = y_test[["id", "era", "numerai_meta_model", "target_cyrus_v4_20"]].rename(
    columns={"target_cyrus_v4_20": "target"}
)

for target, target_name in zip(cfg.targets, cfg.target_names):
    print(f"Generating predictions for {target}")
    y_pred = []
    for i in range(cfg.era_bins):
        model = lgb.Booster(model_file=cfg.base_dir / f"lgb{i}_{target_name}.txt")
        y_test[f"lgb{i}_{target_name}"] = model.predict(x_test)
    print(y_test.head())

y_test.to_csv(cfg.base_dir / "y_pred.csv", index=False)
