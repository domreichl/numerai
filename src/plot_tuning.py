import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import Config


cfg = Config()
folder = cfg.results_dir / "tuning"
fig, axs = plt.subplots(3, 2)
fig.set_figheight(10)
fig.set_figwidth(20)

df = pd.read_csv(folder / "base_estimators_colsample.csv")
for i, bins in enumerate([4, 10]):
    axs[0, i].set_title(
        f"era_bins={bins}, max_depth=7, num_leaves=31, learning_rate=0.02"
    )
    axs[0, i].axhline(0.04, color="green", linewidth=3)
    sns.boxplot(
        x="n_estimators",
        y="CORR",
        hue="colsample_bytree",
        data=df[df["era_bins"] == bins],
        palette="vlag",
        ax=axs[0, i],
    )

df2 = pd.read_csv(folder / "base_depth_leaves.csv")
for i, bins in enumerate([4, 10]):
    axs[1, i].set_title(
        f"era_bins={bins}, n_estimators=500, colsample_bytree=0.1, learning_rate=0.02"
    )
    axs[1, i].axhline(0.04, color="green", linewidth=3)
    sns.boxplot(
        x="max_depth",
        y="CORR",
        hue="num_leaves",
        data=df2[df2["era_bins"] == bins],
        palette="vlag",
        ax=axs[1, i],
    )

df3 = pd.read_csv(folder / "base_learning_rate.csv")
for i, bins in enumerate([4, 10]):
    axs[2, i].set_title(
        f"era_bins={bins}, n_estimators=500, colsample_bytree=0.1, max_depth=5, num_leaves=31"
    )
    axs[2, i].axhline(0.04, color="green", linewidth=3)
    sns.boxplot(
        x="learning_rate",
        y="CORR",
        data=df3[df3["era_bins"] == bins],
        palette="vlag",
        ax=axs[2, i],
    )

plt.tight_layout()
plt.show()
