import optuna
import numpy as np
import pandas as pd
import lightgbm as lgb
from numerai_tools.scoring import numerai_corr

from utils.config import Config
from utils.data import load_train_data, split_df_into_bins, split_train_test, split_x_y


autoenc = False
results_lst = []
cfg = Config()
dfs = split_df_into_bins(
    load_train_data(cfg.data_dir, cfg.features, cfg.targets), cfg.era_bins
)

hparams = {
    "n_estimators": [500, 1000, 5000],
    "max_depth": [5, 7],
    "num_leaves": [21, 31],
    "learning_rate": [0.01, 0.02, 0.05],
    "colsample_bytree": [0.1],
}

if autoenc:
    print("Loading autoencoded features")
    x_lst = split_df_into_bins(
        pd.read_parquet(cfg.results_dir / "autoenc/train_deep_128_bs512_post.parquet"),
        cfg.era_bins,
    )

for i, df in enumerate(dfs):
    print(f"\n{'*'*13}\n{'*'*5} {i} {'*'*5}\n{'*'*13}\n")
    (x_train, y_train), (x_test, y_test) = map(split_x_y, split_train_test(df))
    print(x_train.shape, y_train.shape)
    print(x_test.shape, y_test.shape)

    if autoenc:
        x_train, x_test = split_train_test(x_lst[0])
        del x_train["era"], x_test["era"]
        print(x_train.shape, y_train.shape)
        print(x_test.shape, y_test.shape)

    def objective(trial) -> float:
        model = lgb.LGBMRegressor(
            n_estimators=trial.suggest_int("n_estimators", 1, 5000),
            max_depth=trial.suggest_int("max_depth", 1, 10),
            num_leaves=trial.suggest_int("num_leaves", 1, 31),
            learning_rate=trial.suggest_float("learning_rate", 0.0, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.1, 1.0),
            force_col_wise=True,
        )
        corrs = []
        for target in cfg.targets:
            model.fit(x_train, y_train[target])
            y_test["prediction"] = model.predict(x_test)
            per_era_corr = y_test.groupby("era").apply(
                lambda x: numerai_corr(x[["prediction"]], x[target])
            )
            corrs.append(per_era_corr.mean())
        return float(np.mean(corrs))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GridSampler(hparams),
    )
    study.optimize(objective)
    results = study.trials_dataframe()
    results = results[["params_" + k for k in hparams.keys()] + ["value"]]
    results.columns = [k for k in hparams.keys()] + ["CORR"]
    results.sort_values("CORR", ascending=False, inplace=True)
    results_lst.append(results.assign(bin=i, era_bins=cfg.era_bins))

pd.concat(results_lst).to_csv(cfg.results_dir / "tuning/base.csv", index=False)
