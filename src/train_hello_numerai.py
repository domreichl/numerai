import json, cloudpickle
import pandas as pd
import lightgbm as lgb
from numerai_tools.scoring import numerai_corr, correlation_contribution

from utils.config import Config


cfg = Config()

with open(cfg.data_dir / "features.json") as feature_file:
    feature_metadata = json.load(feature_file)
feature_set = feature_metadata["feature_sets"][cfg.feature_set]
columns = ["era", "data_type", "target"] + feature_set

train = pd.read_parquet(cfg.data_dir / "train_int8.parquet", columns=columns)
train = train[train["era"].isin(train["era"].unique()[::4])]

model = lgb.LGBMRegressor(
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=5,
    num_leaves=2**5 - 1,
    colsample_bytree=0.1,
)
model.fit(train[feature_set], train["target"])


validation = pd.read_parquet(cfg.data_dir / "validation_int8.parquet", columns=columns)
validation = validation[validation["data_type"] == "validation"]
del validation["data_type"]
validation = validation[validation["era"].isin(validation["era"].unique()[::4])]

last_train_era = int(train["era"].unique()[-1])
eras_to_embargo = [str(era).zfill(4) for era in [last_train_era + i for i in range(4)]]
validation = validation[~validation["era"].isin(eras_to_embargo)]

validation["prediction"] = model.predict(validation[feature_set])
print("VALIDATION PREDICTIONS\n", validation["prediction"])
validation[["era", "prediction", "target"]]
validation["meta_model"] = pd.read_parquet(cfg.data_dir / "meta_model.parquet")[
    "numerai_meta_model"
]


per_era_corr = validation.groupby("era").apply(
    lambda x: numerai_corr(x[["prediction"]].dropna(), x["target"].dropna())
)
per_era_mmc = (
    validation.dropna()
    .groupby("era")
    .apply(
        lambda x: correlation_contribution(
            x[["prediction"]], x["meta_model"], x["target"]
        )
    )
)
corr_mean = per_era_corr.mean()
corr_std = per_era_corr.std(ddof=0)
corr_sharpe = corr_mean / corr_std
corr_max_drawdown = (
    per_era_corr.cumsum().expanding(min_periods=1).max() - per_era_corr.cumsum()
).max()
mmc_mean = per_era_mmc.mean()
mmc_std = per_era_mmc.std(ddof=0)
mmc_sharpe = mmc_mean / mmc_std
mmc_max_drawdown = (
    per_era_mmc.cumsum().expanding(min_periods=1).max() - per_era_mmc.cumsum()
).max()
metrics = pd.DataFrame(
    {
        "mean": [corr_mean, mmc_mean],
        "std": [corr_std, mmc_std],
        "sharpe": [corr_sharpe, mmc_sharpe],
        "max_drawdown": [corr_max_drawdown, mmc_max_drawdown],
    },
    index=["CORR", "MMC"],
).T
print("METRICS\n", metrics)


live_features = pd.read_parquet(cfg.data_dir / "live_int8.parquet", columns=feature_set)
live_predictions = model.predict(live_features[feature_set])
live_predictions = pd.Series(live_predictions, index=live_features.index).to_frame(
    "prediction"
)
print("LIVE PREDICTIONS\n", live_predictions)
live_predictions.to_csv("live_predictions.csv", sep=";", index=False)


def predict(live_features: pd.DataFrame) -> pd.DataFrame:
    live_predictions = model.predict(live_features[feature_set])
    submission = pd.Series(live_predictions, index=live_features.index)
    return submission.to_frame("prediction")


with open("predict_hello_numerai.pkl", "wb") as f:
    f.write(cloudpickle.dumps(predict))
