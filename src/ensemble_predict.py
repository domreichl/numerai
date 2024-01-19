import pandas as pd

from utils.config import Config
from utils.data import load_test_data, split_x_y


cfg = Config()
_, y_test = split_x_y(load_test_data(cfg.data_dir, cfg.features, cfg.targets))
era_info = y_test[["id", "era"]].copy()
results = y_test[["id", "era", "target_cyrus_v4_20", "numerai_meta_model"]].set_index(
    "id"
)

for target_name, target in zip(cfg.target_names, cfg.targets):
    print(f"Ensembling predictions for {target_name}")

    # add era column to trimmed prediction data
    preds = pd.merge(
        pd.read_csv(cfg.base_dir / f"y_pred_{target_name}.csv").drop(columns=[target]),
        era_info,
        on="id",
    )

    # create a prediction column per base_idx
    df = (
        preds[preds["base_idx"] == 0]
        .rename(columns={"prediction": f"lgb_0"})
        .drop(columns="base_idx")
    )
    for i in range(1, preds["base_idx"].max() + 1):
        df = pd.merge(
            df,
            preds[preds["base_idx"] == i]
            .rename(columns={"prediction": f"lgb_{i}"})
            .drop(columns="base_idx"),
            on=["id", "era"],
            how="outer",
        )
    df.set_index("id", inplace=True)

    # ensemble base model predictions
    pred_cols = [col for col in df.columns if col.startswith("lgb")]
    results[f"ensemble_{target_name}"] = (
        df.groupby("era")[pred_cols].rank(pct=True).mean(axis=1)
    )

results.to_csv(cfg.results_dir / f"ensemble_preds_{cfg.feature_set}.csv")
