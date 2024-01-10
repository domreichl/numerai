import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import Config


cfg = Config()

fig, axs = plt.subplots(3, 2)
fig.set_figheight(10)
fig.set_figwidth(20)

df = pd.read_csv(cfg.results_dir / "tuning_base_estimators_colsample.csv", sep=";")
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

df2 = pd.read_csv(cfg.results_dir / "tuning_base_depth_leaves.csv", sep=";")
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

df3 = pd.read_csv(cfg.results_dir / "tuning_base_learning_rate.csv", sep=";")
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


## PLOT EVALUATION RESULTS
# df = pd.read_csv(cfg.eval_file_path)
# metrics = df.columns[:9]
# fig, axs = plt.subplots(len(metrics), 1)
# fig.set_figheight(10)
# fig.set_figwidth(20)
# for i, metric in enumerate(metrics.keys()):
#     sns.barplot(x="Model", y=metric, data=df, ax=axs[i])
# plt.show()
