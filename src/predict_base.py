import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.preprocessing import load_data, split_df_into_bins, split_x_y


results_train, results_test = [], []
cfg = Config()

train_dfs = split_df_into_bins(
    load_data("train", cfg.data_dir, cfg.features), cfg.era_bins
)
x_test, y_test = split_x_y(load_data("test", cfg.data_dir, cfg.features))

for i in range(cfg.era_bins):
    print(f"\n{'*'*13}\n{'*'*5} {i} {'*'*5}\n{'*'*13}\n")
    model = lgb.Booster(model_file=cfg.base_dir / f"lgb{i}.txt")
    for j, df in enumerate(train_dfs):
        if j == i:
            continue  # don't predict on training data
        x, y = split_x_y(df.copy())
        y["prediction"] = model.predict(x)
        y["base_idx"] = i
        results_train.append(y.copy())

    y = y_test.copy()
    y["prediction"] = model.predict(x_test)
    y["base_idx"] = i
    results_test.append(y.copy())

pd.concat(results_train).to_csv(cfg.base_dir / f"train_predictions.csv", index=False)
pd.concat(results_test).to_csv(cfg.base_dir / f"test_predictions.csv", index=False)
