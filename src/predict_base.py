import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.preprocessing import load_data, split_df_into_bins, split_x_y


results = []
cfg = Config()
dfs = split_df_into_bins(load_data("train", cfg.data_dir, cfg.features), cfg.era_bins)

for i in range(cfg.era_bins):
    model = lgb.Booster(model_file=cfg.base_model_dir / f"lgb{i}.txt")
    for j, df in enumerate(dfs):
        if j == i:
            continue  # don't predict on training data
        print(f"testing on {j}")
        x_test, y_test = split_x_y(df.copy())
        y_test["prediction"] = model.predict(x_test)
        y_test["base_idx"] = i
        results.append(y_test)

pd.concat(results).to_csv(cfg.base_model_dir / f"predictions.csv", index=False)
