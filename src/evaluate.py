import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import Config
from utils.evaluation import evaluate_model
from utils.preprocessing import load_data, split_x_y


cfg = Config()
x_val, y_val = split_x_y(
    np.array_split(load_data("full", cfg.data_dir, cfg.feature_set), cfg.era_bins)[-2]
)
models, metrics = list(), dict()

for i in range(cfg.era_bins - 2):
    models.append(f"lgb{i}")
    results = evaluate_model(
        x_val, y_val, cfg.results_dir / f"base_{cfg.feature_set}/lgb{i}.txt"
    )
    for k, v in results.items():
        if i == 0:
            metrics[k] = [v]
        else:
            metrics[k].append(v)

models.append("lgb_mean")
for k, v in metrics.items():
    metrics[k].append(np.mean(v))

models.append("hello_numerai")
results = evaluate_model(
    x_val, y_val, cfg.results_dir / f"models/{cfg.feature_set}.pkl"
)
for k, v in results.items():
    metrics[k].append(v)
df = pd.DataFrame(metrics).assign(Model=models)
print(df)

fig, axs = plt.subplots(len(metrics), 1)
fig.set_figheight(10)
fig.set_figwidth(20)
for i, metric in enumerate(metrics.keys()):
    sns.barplot(x="Model", y=metric, data=df, ax=axs[i])
plt.show()
