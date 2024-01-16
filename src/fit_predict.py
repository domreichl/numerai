import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import (
    get_feature_set,
    load_train_data,
    load_test_data,
    split_df_into_bins,
    split_x_y,
)


y_pred = []
cfg = Config()
features = get_feature_set(cfg.data_dir, cfg.features)
targets = ["target"]
dfs = split_df_into_bins(load_train_data(cfg.data_dir, features, targets), cfg.era_bins)
x_test, y_test = split_x_y(load_test_data(cfg.data_dir, features, targets))
for i, df_train in enumerate(dfs):
    print(f"\n{'*'*13}\n{'*'*5} {i} {'*'*5}\n{'*'*13}\n")
    x_train, y_train = split_x_y(df_train)
    model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
    model.fit(x_train, y_train["target"])
    model.booster_.save_model(cfg.base_dir / f"lgb{i}.txt")
    y_pred.append(y_test.assign(prediction=model.predict(x_test), base_idx=i))
pd.concat(y_pred).to_csv(cfg.base_dir / "y_pred.csv", index=False)
