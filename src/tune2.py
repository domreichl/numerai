import optuna
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import Pool, CatBoostRegressor
from numerai_tools.scoring import numerai_corr, correlation_contribution

from utils.config import Config
from utils.data import load_train_data, split_df_into_bins, split_train_test, split_x_y

algorithm = "catboost"  # {"lightgbm", "catboost"}
cfg = Config()
outfile = cfg.results_dir / "tuning/base.csv"
dfs = split_df_into_bins(
    load_train_data(cfg.data_dir, cfg.features, cfg.targets), cfg.era_bins
)

for i, df in enumerate(dfs):
    if i < 5:
        continue
    print(f"\n{'*'*13}\n{'*'*5} {i} {'*'*5}\n{'*'*13}\n")
    (x_train, y_train), (x_test, y_test) = map(split_x_y, split_train_test(df))
    print(x_train.shape, y_train.shape)
    print(x_test.shape, y_test.shape)

    def objective(trial) -> float:
        if algorithm == "lightgbm":
            model = lgb.LGBMRegressor(
                n_estimators=trial.suggest_int("n_estimators", 5, 10000),
                max_depth=trial.suggest_int("max_depth", 1, 7),
                num_leaves=trial.suggest_int("num_leaves", 2, 51),
                learning_rate=0.01,  # DONE
                colsample_bytree=0.1,  # DONE
                min_child_samples=200,  # DONE
                force_col_wise=True,
            )
        elif algorithm == "catboost":
            model = CatBoostRegressor(
                iterations=350,
                depth=5,
                learning_rate=0.05,
            )

        scores = []
        for target in cfg.targets:
            if algorithm == "lightgbm":
                model.fit(x_train, y_train[target])
                y_test["prediction"] = model.predict(x_test)
            elif algorithm == "catboost":
                model.fit(Pool(x_train, y_train[target], cat_features=list(range(5))))
                y_test["prediction"] = model.predict(
                    Pool(x_test, cat_features=list(range(5)))
                )
            per_era_corr = y_test.groupby("era").apply(
                lambda era: numerai_corr(era[["prediction"]], era[target])
            )
            per_era_mmc = y_test.groupby("era").apply(
                lambda era: correlation_contribution(
                    era[["prediction"]], era["numerai_meta_model"], era[target]
                )
            )
            score = 0.5 * per_era_corr.mean() + 2.0 * per_era_mmc.mean()
            scores.append(score)
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GridSampler(
            {
                # "n_estimators": [500, 1000, 5000, 10000],
                # "max_depth": [5, 7],
                # "num_leaves": [21, 31],
                # "iterations": [350, 400],
            }
        ),
    )
    study.optimize(objective)
    results = study.trials_dataframe().assign(
        bin=i, era_bins=cfg.era_bins, algorithm=algorithm
    )
    if outfile.exists():
        results = pd.concat([pd.read_csv(outfile), results])
    results.to_csv(outfile, index=False)
