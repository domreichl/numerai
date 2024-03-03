import pickle
import lightgbm as lgb
import xgboost as xgb
from catboost import Pool, CatBoostRegressor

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
        if i not in cfg.selected_bins_idx:
            print(f"Skipping era bin {i}")
            continue
        if cfg.algorithm == "lightgbm":
            model = lgb.Booster(model_file=cfg.base_dir / f"lgb{i}_{target_name}.txt")
            y_test[f"lgb{i}_{target_name}"] = model.predict(x_test)
        elif cfg.algorithm == "xgboost":
            model = xgb.Booster(model_file=cfg.base_dir / f"xgb{i}_{target_name}.txt")
            y_test[f"xgb{i}_{target_name}"] = model.predict(xgb.DMatrix(x_test.values))
        elif cfg.algorithm == "catboost":
            model = CatBoostRegressor().load_model(
                cfg.base_dir / f"cb{i}_{target_name}.txt"
            )
            y_test[f"cb{i}_{target_name}"] = model.predict(
                Pool(x_test, cat_features=list(range(5)))
            )
        elif cfg.algorithm == "hgboost":
            with open(cfg.base_dir / f"hgb{i}_{target_name}.pkl", "rb") as f:
                model = pickle.load(f)
            y_test[f"hgb{i}_{target_name}"] = model.predict(x_test)
    print(y_test.head())

outfile = cfg.base_dir / f"y_pred_{cfg.algorithm}.csv"
y_test.to_csv(outfile, index=False)
