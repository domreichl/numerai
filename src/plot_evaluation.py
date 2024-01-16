import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import Config


cfg = Config()

df = pd.read_csv(cfg.eval_file_path)
df.index = df["model"] + "_" + df["era_bins"].astype(str)
df.index.name = "Model"
df.drop(
    columns=["model", "features", "era_bins", "data_version", "pred_std"], inplace=True
)
df = pd.concat(
    [df[[col]].rename(columns={col: "Score"}).assign(Metric=col) for col in df.columns]
).reset_index()
df["EraBins"] = df["Model"].str.split("_").str[-1].astype(int)
df["Model"] = df["Model"].str.split("_").str[0]
print(df)

fig, axs = plt.subplots(3, 1)
fig.set_figheight(10)
fig.set_figwidth(20)
axs[0].title.set_text("Test Set Performance")
sns.barplot(
    x="Metric",
    y="Score",
    hue="Model",
    data=df[df["Metric"].isin(["corr_mean", "mmc_mean", "corr_std", "mmc_std"])],
    ax=axs[0],
)
sns.barplot(
    x="Metric",
    y="Score",
    hue="Model",
    data=df[
        df["Metric"].isin(
            ["corr_sharpe", "mmc_sharpe", "corr_max_drawdown", "mmc_max_drawdown"]
        )
    ],
    ax=axs[1],
)
sns.barplot(
    x="Metric",
    y="Score",
    hue="EraBins",
    data=df[df["Metric"].isin(["corr_mean", "mmc_mean", "corr_sharpe", "mmc_sharpe"])],
    ax=axs[2],
).set(yscale="log")
plt.show()
