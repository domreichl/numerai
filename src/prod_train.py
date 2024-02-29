import sys
import pandas as pd
import lightgbm as lgb
from tensorflow import keras

from utils.config import Config
from utils.data import download_data, load_full_data, split_df_into_bins, split_x_y

assert sys.version_info.major == 3
assert sys.version_info.minor == 10

autoenc = False
cfg = Config()
cfg.prod_dir.mkdir()

if autoenc:
    print("Loading autoencoded features")
    suffix = "deep_128_bs512"
    x_lst = split_df_into_bins(
        pd.read_parquet(cfg.results_dir / f"autoenc/prod_{suffix}_post.parquet"),
        cfg.era_bins,
    )
    autoencoder = keras.models.load_model(
        cfg.models_dir / f"autoencoders/prod_{suffix}"
    )
    autoencoder.encoder.save(cfg.prod_dir / "autoencoder.keras")
else:
    download_data(cfg.data_files)

dfs = split_df_into_bins(
    load_full_data(cfg.data_dir, cfg.features, cfg.targets), cfg.era_bins
)

for i, df in enumerate(dfs):
    if i not in cfg.selected_bins_idx:
        print(f"Skipping era bin {i}")
        continue
    x_train, y_train = split_x_y(df)
    if autoenc:
        x_train = x_lst[i].drop(columns=["era"])
    for target, target_name in zip(cfg.targets, cfg.target_names):
        model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
        model.fit(x_train, y_train[target])
        model.booster_.save_model(cfg.prod_dir / f"lgb{i}_{target_name}.txt")
