import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_train_data, load_test_data, split_x_y, split_df_into_bins
from utils.prediction import evaluate_predictions


def process_encodings(df, non_zero_cols=[], n_bins=5):
    if non_zero_cols:
        df = df[["era"] + non_zero_cols]
    df = df.groupby("era").rank(pct=True).assign(era=df["era"])
    df = (
        df.drop(columns=["era"])
        .apply(lambda col: pd.cut(col, bins=n_bins, labels=list(range(n_bins))))
        .assign(era=df["era"])
    )
    return df


def fit_eval_lgb_model(cfg, x_train, y_train, x_test, y_test):
    x_lst = split_df_into_bins(x_train, cfg.era_bins)
    y_lst = split_df_into_bins(y_train, cfg.era_bins)
    preds = pd.DataFrame({"era": y_test["era"]})
    for i, (x, y) in enumerate(zip(x_lst, y_lst)):
        model = lgb.LGBMRegressor(**cfg.base_params, force_row_wise=True)
        model.fit(x.drop(columns=["era"]), y[target])
        preds[i] = model.predict(x_test.drop(columns=["era"]))
    y_test["prediction"] = preds.groupby("era").rank(pct=True).mean(axis=1)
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
    assert cfg.feature_set == "small"
    results.append(
        fit_eval_lgb_model(cfg, x_train_orig, y_train, x_test_orig, y_test).assign(
            features=cfg.feature_set, depth="none"
        )
    )
del x_train_orig, x_test_orig

for depth in ["shallow", "deep"]:
    for latent_space_size in [32, 64, 128, 256, 512]:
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
        x_train = process_encodings(x_train, non_zero_cols)
        x_test = process_encodings(x_test, non_zero_cols)
        results.append(
            fit_eval_lgb_model(cfg, x_train, y_train, x_test, y_test).assign(
                features=f"binned_{latent_space_size}", depth=depth
            )
        )

pd.concat(results).to_csv(cfg.results_dir / "autoenc/lgb_evaluation.csv", index=False)
