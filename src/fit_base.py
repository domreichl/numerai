import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.preprocessing import load_data, split_df_into_bins, split_x_y


cfg = Config()
dfs = split_df_into_bins(load_data("train", cfg.data_dir, cfg.features), cfg.era_bins)

for i, df_train in enumerate(dfs):
    print(f"\n{'*'*13}\n{'*'*5} {i} {'*'*5}\n{'*'*13}\n")
    x_train, y_train = split_x_y(df_train)
    model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
    model.fit(x_train, y_train["target"])
    model.booster_.save_model(cfg.base_model_dir / f"lgb{i}.txt")
