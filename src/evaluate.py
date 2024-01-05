import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from numerai_tools.scoring import numerai_corr, correlation_contribution

from utils.config import Config
from utils.preprocessing import load_data


cfg = Config()
bins = cfg.era_bins
dfs = load_data(cfg.data_dir, cfg.feature_set, bins, include_meta_model=True)
val, test = dfs[-2], dfs[-1]
X_val = val.drop(columns=["id", "era", "target", "numerai_meta_model"])
y_val = val[["id", "era", "target", "numerai_meta_model"]]

## TODO: STACKING with meta model: NN with x = bin model predictions and y = target

predictions = []
# for i in range(bins):
for i in range(bins - 2):
    # model = lgb.Booster(model_file=f'results/models/lgb{i}.txt')
    model = lgb.Booster(model_file=f"../results/models/negMAE/lgb{i}.txt")
    y = y_val.copy()
    y["prediction"] = model.predict(X_val)
    y["model_index"] = i
    predictions.append(y)
predictions = pd.concat(predictions)
y_avg = y_val.copy()
print(predictions.groupby("id")["prediction"].mean().values)
y_avg["prediction"] = predictions.groupby("id")["prediction"].mean().values
y_avg["model_index"] = 999
predictions = pd.concat([predictions, y_avg], ignore_index=True)

print(predictions)

# per_era_corr = predictions.groupby("era").apply(
#     lambda x: numerai_corr(x[["prediction"]], x["target"])
# )
# per_era_corr.plot(
#     title="Validation CORR per Era",
#     kind="bar",
#     figsize=(8, 4),
#     xticks=[],
#     legend=False,
#     snap=False,
# )
# plt.show()
per_bin_corr = predictions.groupby("model_index").apply(
    lambda x: numerai_corr(x[["prediction"]], x["target"])
)
per_bin_corr.plot(
    title="Validation CORR per Bin",
    kind="bar",
    figsize=(8, 4),
    legend=False,
    # snap=False,
)
plt.show()
exit()


corr_mean = per_era_corr.mean()
print("MEAN CORR:", corr_mean)
per_era_corr.plot(
    title="Validation CORR",
    kind="bar",
    figsize=(8, 4),
    xticks=[],
    legend=False,
    snap=False,
)
plt.show()
per_era_corr.cumsum().plot(
    title="Cumulative Validation CORR", kind="line", figsize=(8, 4), legend=False
)
plt.show()
exit()

per_era_mmc = (
    df.dropna()
    .groupby("era")
    .apply(
        lambda x: correlation_contribution(
            x[["prediction"]], x["meta_model"], x["target"]
        )
    )
)

print("PER_ERA_MMC")
print(per_era_mmc)


# # Plot the per-era correlation
# per_era_corr.plot(
#     title="Validation CORR",
#     kind="bar",
#     figsize=(8, 4),
#     xticks=[],
#     legend=False,
#     snap=False,
# )
# per_era_mmc.plot(
#     title="Validation MMC",
#     kind="bar",
#     figsize=(8, 4),
#     xticks=[],
#     legend=False,
#     snap=False,
# )

# # Plot the cumulative per-era correlation
# per_era_corr.cumsum().plot(
#     title="Cumulative Validation CORR", kind="line", figsize=(8, 4), legend=False
# )
# per_era_mmc.cumsum().plot(
#     title="Cumulative Validation MMC", kind="line", figsize=(8, 4), legend=False
# )

# # Compute performance metrics
# corr_mean = per_era_corr.mean()
# corr_std = per_era_corr.std(ddof=0)
# corr_sharpe = corr_mean / corr_std
# corr_max_drawdown = (
#     per_era_corr.cumsum().expanding(min_periods=1).max() - per_era_corr.cumsum()
# ).max()

# mmc_mean = per_era_mmc.mean()
# mmc_std = per_era_mmc.std(ddof=0)
# mmc_sharpe = mmc_mean / mmc_std
# mmc_max_drawdown = (
#     per_era_mmc.cumsum().expanding(min_periods=1).max() - per_era_mmc.cumsum()
# ).max()

# pd.DataFrame(
#     {
#         "mean": [corr_mean, mmc_mean],
#         "std": [corr_std, mmc_std],
#         "sharpe": [corr_sharpe, mmc_sharpe],
#         "max_drawdown": [corr_max_drawdown, mmc_max_drawdown],
#     },
#     index=["CORR", "MMC"],
# ).T
