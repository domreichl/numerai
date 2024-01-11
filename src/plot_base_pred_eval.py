import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import Config


cfg = Config()

df = pd.read_csv(cfg.pred_eval_file_path)
plt.figure(figsize=(20, 10))
sns.barplot(x="era_bins", y="CORR", data=df, color="#373737")
sns.barplot(x="era_bins", y="CORR", hue="base_model", data=df)
plt.title(
    "Performance of Base Models Evaluated on Predictions for Non-Train Bins of the Train Set"
)
plt.show()
