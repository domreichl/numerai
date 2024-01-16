import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_data, split_df_into_bins, split_x_y


results_val, results_test = [], []
cfg = Config()
x_val, y_val = split_x_y(
    split_df_into_bins(load_data("train", cfg.data_dir, cfg.features), cfg.era_bins)[-1]
)
x_test, y_test = split_x_y(load_data("test", cfg.data_dir, cfg.features))

for i in range(cfg.era_bins - 1):
    model = lgb.Booster(model_file=cfg.base_dir / f"lgb{i}.txt")
    print(f"Generating predictions with lgb{i}")
    results_val.append(y_val.assign(prediction=model.predict(x_val), base_idx=i))
    results_test.append(y_test.assign(prediction=model.predict(x_test), base_idx=i))

pd.concat(results_val).to_csv(cfg.base_dir / "val_predictions.csv", index=False)
pd.concat(results_test).to_csv(cfg.base_dir / "test_predictions.csv", index=False)
