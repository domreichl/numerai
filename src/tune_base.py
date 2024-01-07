import optuna
import numpy as np
import pandas as pd
import lightgbm as lgb
from numerai_tools.scoring import numerai_corr

from utils.config import Config
from utils.preprocessing import load_data, split_train_test


cfg = Config()
bins = cfg.era_bins
hparams = cfg.tuning_base_params
df = load_data("full", cfg.data_dir, cfg.feature_set)
dfs = np.array_split(df, bins)

results_lst = []
for i, df in enumerate(dfs[:-2]):
    print(f"\n{'*'*13}\n{'*'*5} {i} {'*'*5}\n{'*'*13}\n")
    x_train, y_train, x_test, y_test = split_train_test(df)

    def objective(trial) -> float:
        model = lgb.LGBMRegressor(
            n_estimators=trial.suggest_int("n_estimators", 1, 5000),
            max_depth=trial.suggest_int("max_depth", 1, 100),
            num_leaves=trial.suggest_int("num_leaves", 1, 100),
            learning_rate=trial.suggest_float("learning_rate", 0.0, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.1, 1.0),
        )
        model.fit(x_train, y_train["target"])
        y_test["prediction"] = model.predict(x_test)
        per_era_corr = y_test.groupby("era").apply(
            lambda x: numerai_corr(x[["prediction"]], x["target"])
        )
        return float(per_era_corr.mean())

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GridSampler(hparams),
    )
    study.optimize(objective)
    results = study.trials_dataframe()
    results = results[["params_" + k for k in hparams.keys()] + ["value"]]
    results.columns = [k for k in hparams.keys()] + ["CORR"]
    results.sort_values("CORR", ascending=False, inplace=True)
    results_lst.append(results.assign(bin=i))

pd.concat(results_lst).to_csv(cfg.results_dir / "base/tuning.csv", sep=";", index=False)
