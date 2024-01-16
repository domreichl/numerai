import pandas as pd

from utils.config import Config
from utils.data import load_test_data, split_x_y
from utils.prediction import process_predictions, evaluate_predictions


results = []
cfg = Config()
_, y_test = split_x_y(load_test_data(cfg.data_dir, cfg.features, cfg.targets))
y_test = y_test[["id", "era", "numerai_meta_model"]]
for target_name, target in zip(cfg.target_names, cfg.targets):
    print(f"Evaluating {target_name}")
    y_pred = process_predictions(
        pd.merge(
            pd.read_csv(cfg.base_dir / f"y_pred_{target_name}.csv"),
            y_test,
            on="id",
            how="left",
        ).rename(columns={target: "target"})
    )
    pred_cols = list(y_pred.columns)[: cfg.era_bins]
    y_pred["ensemble"] = y_pred.groupby("era")[pred_cols].rank(pct=True).mean(axis=1)
    pred_cols.append("ensemble")
    results.append(
        pd.concat(
            [
                evaluate_predictions(
                    y_pred.drop(columns=pred_cols).assign(prediction=y_pred[col])
                ).assign(model=col)
                for col in pred_cols
            ]
        ).assign(target=target_name)
    )
results = pd.concat(results).assign(
    features=cfg.feature_set_size,
    era_bins=cfg.era_bins,
    data_version=cfg.data_version,
)

if cfg.eval_file_path.exists():
    results = pd.concat([pd.read_csv(cfg.eval_file_path), results])
results.to_csv(cfg.eval_file_path, index=False)
