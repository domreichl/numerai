import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import Config


cfg = Config()
df = pd.read_csv(cfg.results_dir / "base/tuning.csv", sep=";")
hparams = df.columns[:-2]

fig, axs = plt.subplots(len(hparams), 3)
fig.set_figheight(10)
fig.set_figwidth(20)

for i, estimator in enumerate(["mean", "max"]):
    axs[0, i].set_title(estimator.upper())
    for j, name in enumerate(hparams):
        sns.barplot(
            x=name, y="CORR", data=df, ax=axs[j, i], estimator=estimator
        ).set_yscale("log")

axs[0, 2].set_title("Isolated Tuning")
for i, name in enumerate(hparams):
    sns.barplot(
        x=name,
        y="CORR",
        data=pd.read_csv(cfg.results_dir / f"base/tuning_{name}.csv", sep=";"),
        ax=axs[i, 2],
        estimator="mean",
    ).set_yscale("log")

plt.tight_layout()
plt.show()


## PLOT EVALUATION RESULTS
df = pd.read_csv(cfg.eval_file_path)
metrics = df.columns[:9]
fig, axs = plt.subplots(len(metrics), 1)
fig.set_figheight(10)
fig.set_figwidth(20)
for i, metric in enumerate(metrics.keys()):
    sns.barplot(x="Model", y=metric, data=df, ax=axs[i])
plt.show()
