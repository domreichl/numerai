import pickle
import lightgbm as lgb
import xgboost as xgb
from catboost import Pool, CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from utils.config import Config
from utils.data import load_train_data, split_df_into_bins, split_x_y

cfg = Config()

dfs = split_df_into_bins(
    load_train_data(cfg.data_dir, cfg.features, cfg.targets), cfg.era_bins
)

for target, target_name in zip(cfg.targets, cfg.target_names):
    print(f"Fitting models for {target}")
    for i, df_train in enumerate(dfs):
        if i not in cfg.selected_bins_idx:
            print(f"Skipping era bin {i}")
            continue
        x_train, y_train = split_x_y(df_train)
        if cfg.algorithm == "lightgbm":
            model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
            model.fit(x_train, y_train[target])
            model.booster_.save_model(cfg.base_dir / f"lgb{i}_{target_name}.txt")
        elif cfg.algorithm == "xgboost":
            model = xgb.XGBRegressor(
                n_estimators=1000,
                max_depth=cfg.base_params["max_depth"],
                max_leaves=cfg.base_params["num_leaves"],
            )
            model.fit(x_train, y_train[target])
            model.save_model(cfg.base_dir / f"xgb{i}_{target_name}.txt")
        elif cfg.algorithm == "catboost":
            model = CatBoostRegressor(iterations=100, depth=5, learning_rate=0.5)
            train_pool = Pool(x_train, y_train[target], cat_features=list(range(5)))
            model.fit(train_pool)
            model.save_model(cfg.base_dir / f"cb{i}_{target_name}.txt")
        elif cfg.algorithm == "hgboost":
            model = HistGradientBoostingRegressor(
                max_iter=500,
                max_depth=cfg.base_params["max_depth"],
                max_leaf_nodes=cfg.base_params["num_leaves"],
            )
            model.fit(x_train, y_train[target])
            with open(cfg.base_dir / f"hgb{i}_{target_name}.pkl", "wb") as f:
                pickle.dump(model, f)
