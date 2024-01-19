import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_test_data, split_x_y


cfg = Config()
x_test, y_test = split_x_y(load_test_data(cfg.data_dir, cfg.features, cfg.targets))

for target, target_name in zip(cfg.targets, cfg.target_names):
    print(f"Generating predictions for {target}")
    y_pred = []
    for i in range(cfg.era_bins):
        model = lgb.Booster(model_file=cfg.base_dir / f"lgb{i}_{target_name}.txt")
        y_pred.append(
            y_test[["id", target]].assign(prediction=model.predict(x_test), base_idx=i)
        )
    pd.concat(y_pred).to_csv(cfg.base_dir / f"y_pred_{target_name}.csv", index=False)
