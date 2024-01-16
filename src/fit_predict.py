import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_train_data, load_test_data, split_df_into_bins, split_x_y


cfg = Config()
dfs = split_df_into_bins(
    load_train_data(cfg.data_dir, cfg.features, cfg.targets), cfg.era_bins
)
x_test, y_test = split_x_y(load_test_data(cfg.data_dir, cfg.features, cfg.targets))
for target, target_name in zip(cfg.targets, cfg.target_names):
    print(f"Fitting models for {target}")
    y_pred = []
    for i, df_train in enumerate(dfs):
        x_train, y_train = split_x_y(df_train)
        model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
        model.fit(x_train, y_train[target])
        model.booster_.save_model(cfg.base_dir / f"lgb{i}_{target_name}.txt")
        y_pred.append(
            y_test[["id", target]].assign(prediction=model.predict(x_test), base_idx=i)
        )
    pd.concat(y_pred).to_csv(cfg.base_dir / f"y_pred_{target_name}.csv", index=False)
