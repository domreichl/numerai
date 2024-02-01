import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_train_data, load_test_data, split_x_y, split_df_into_bins
from utils.prediction import evaluate_predictions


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
results_dir = cfg.results_dir / "autoenc"
outfile = results_dir / "lgb_evaluation.csv"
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
            features=cfg.feature_set, depth="", batch_size=None
        )
    )
del x_train_orig, x_test_orig

for depth in ["shallow", "deep"]:
    for latent_space_size in [32, 64, 128, 256, 512]:
        for batch_size in [32, 64, 128, 256, 512]:
            suffix = f"{depth}_{latent_space_size}_bs{batch_size}_post.parquet"
            x_train = pd.read_parquet(results_dir / f"train_{suffix}")
            x_test = pd.read_parquet(results_dir / f"test_{suffix}")
            results.append(
                fit_eval_lgb_model(cfg, x_train, y_train, x_test, y_test).assign(
                    depth=depth,
                    features=str(latent_space_size),
                    batch_size=batch_size,
                )
            )

results = pd.concat(results)
if outfile.exists():
    results = pd.concat([pd.read_csv(outfile), results])
results.to_csv(outfile, index=False)
