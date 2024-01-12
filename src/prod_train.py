import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import download_data, load_data, split_df_into_bins, split_x_y

cfg = Config()
cfg.prod_dir.mkdir()

download_data(cfg.data_files)
dfs = split_df_into_bins(load_data("full", cfg.data_dir, cfg.features), cfg.era_bins)

for i, df in enumerate(dfs):
    x_train, y_train = split_x_y(df)
    model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
    model.fit(x_train, y_train["target"])
    model.booster_.save_model(cfg.prod_dir / f"lgb{i}.txt")
