import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_test_data, split_x_y


autoenc = False
cfg = Config()


if autoenc:
    assert cfg.feature_set == "all"
    x_test, y_test = split_x_y(load_test_data(cfg.data_dir, [], cfg.targets))
    x_test = pd.read_parquet(
        cfg.results_dir / "autoenc/all/test_deep_128_bs512_post.parquet"
    ).drop(columns=["era"])
    x_test = x_test.iloc[-len(y_test) :]
else:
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
        if autoenc:
            model_file = cfg.models_dir / f"base/autoenc/lgb{i}_{target_name}.txt"
        else:
            model_file = cfg.base_dir / f"lgb{i}_{target_name}.txt"
        model = lgb.Booster(model_file=model_file)
        y_test[f"lgb{i}_{target_name}"] = model.predict(x_test)
    print(y_test.head())

if autoenc:
    outfile = cfg.models_dir / "base/autoenc/y_pred.csv"
else:
    outfile = cfg.base_dir / "y_pred.csv"
y_test.to_csv(outfile, index=False)
