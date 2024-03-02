import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_train_data, split_df_into_bins, split_x_y, load_full_data


autoenc = False
cfg = Config()


if autoenc:
    assert cfg.feature_set == "all"
    print("Loading autoencoded features")
    x_lst = split_df_into_bins(
        pd.read_parquet(
            cfg.results_dir
            / f"autoenc/{cfg.feature_set}/train_deep_128_bs512_post.parquet"
        ),
        cfg.era_bins,
    )
    df = load_full_data(cfg.data_dir, [], cfg.targets)
    df = df[df["era"].isin([str(era).zfill(4) for era in range(1, 986)])]
    dfs = split_df_into_bins(df, cfg.era_bins)
else:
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
        if autoenc:
            x_train = x_lst[i].drop(columns=["era"])
            outfile = cfg.models_dir / f"base/autoenc/lgb{i}_{target_name}.txt"
        else:
            outfile = cfg.base_dir / f"lgb{i}_{target_name}.txt"
        model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
        model.fit(x_train, y_train[target])
        model.booster_.save_model(outfile)
