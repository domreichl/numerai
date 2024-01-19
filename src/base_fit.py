import lightgbm as lgb

from utils.config import Config
from utils.data import load_train_data, split_df_into_bins, split_x_y


cfg = Config()
dfs = split_df_into_bins(
    load_train_data(cfg.data_dir, cfg.features, cfg.targets), cfg.era_bins
)

for target, target_name in zip(cfg.targets, cfg.target_names):
    print(f"Fitting models for {target}")
    y_pred = []
    for i, df_train in enumerate(dfs):
        x_train, y_train = split_x_y(df_train)
        model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
        model.fit(x_train, y_train[target])
        model.booster_.save_model(cfg.base_dir / f"lgb{i}_{target_name}.txt")
