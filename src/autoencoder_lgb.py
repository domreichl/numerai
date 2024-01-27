import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_train_data, load_test_data, split_x_y
from utils.prediction import evaluate_predictions


def fit_eval_lgb_model(params, x_train, y_train, x_test, y_test):
    model = lgb.LGBMRegressor(**params, force_row_wise=True)
    model.fit(x_train, y_train)
    y_test["prediction"] = model.predict(x_test)
    metrics = evaluate_predictions(y_test)
    print(metrics)
    return metrics


cfg = Config()
fit_baseline = False
target = "target_cyrus_v4_20"
x_train_orig, y_train = split_x_y(load_train_data(cfg.data_dir, cfg.features, [target]))
x_test_orig, y_test = split_x_y(load_test_data(cfg.data_dir, cfg.features, [target]))
y_test = y_test[["id", "era", "numerai_meta_model", target]].rename(
    columns={target: "target"}
)

results = []
if fit_baseline:
    results.append(
        fit_eval_lgb_model(
            cfg.base_params, x_train_orig, y_train[target], x_test_orig, y_test
        ).assign(features=cfg.feature_set, depth="none")
    )
del x_train_orig, x_test_orig

for depth in ["shallow", "deep"]:
    for latent_space_size in [32, 64, 128, 256, 512]:
        # RAW NONZERO AUTOENCODED FEATURES
        x_train = pd.read_parquet(
            cfg.results_dir / f"autoenc/train_{depth}_{latent_space_size}.parquet"
        )
        x_test = pd.read_parquet(
            cfg.results_dir / f"autoenc/test_{depth}_{latent_space_size}.parquet"
        )
        non_zero_cols = list(
            x_train.drop(columns=["era"]).columns[
                (x_train.drop(columns=["era"]).mean() != 0)
            ]
        )
        x_train = x_train[["era"] + non_zero_cols]
        x_test = x_test[["era"] + non_zero_cols]
        results.append(
            fit_eval_lgb_model(
                cfg.base_params,
                x_train.drop(columns=["era"]),
                y_train[target],
                x_test.drop(columns=["era"]),
                y_test,
            ).assign(features=f"raw_{latent_space_size}", depth=depth)
        )

        # RANKED AUTOENCODED FEATURES
        x_train = x_train.groupby("era").rank(pct=True)
        x_test = x_test.groupby("era").rank(pct=True)
        results.append(
            fit_eval_lgb_model(
                cfg.base_params, x_train, y_train[target], x_test, y_test
            ).assign(features=f"ranked_{latent_space_size}", depth=depth)
        )

        # BINNED AUTOENCODED FEATURES
        x_train = x_train.apply(lambda col: pd.cut(col, bins=5, labels=list(range(5))))
        x_test = x_test.apply(lambda col: pd.cut(col, bins=5, labels=list(range(5))))
        results.append(
            fit_eval_lgb_model(
                cfg.base_params, x_train, y_train[target], x_test, y_test
            ).assign(features=f"binned_{latent_space_size}", depth=depth)
        )

pd.concat(results).to_csv(cfg.results_dir / "autoenc/lgb_evaluation.csv", index=False)
