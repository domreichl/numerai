import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import Config
from utils.evaluation import predict_txt_model, predict_pkl_model
from utils.preprocessing import load_data


cfg = Config()
stddevs, models, sizes = [], [], []
for set_size in ["small", "medium"]:
    features = load_data("live", cfg.data_dir, set_size)
    for i in range(cfg.era_bins):
        predictions = predict_txt_model(
            features, cfg.results_dir / f"base_{set_size}/lgb{i}.txt"
        )
        stddevs.append(float(predictions["prediction"].std()))
        models.append(f"lgb{i}")
        sizes.append(set_size)
    predictions = predict_pkl_model(
        features, cfg.results_dir / f"models/{set_size}.pkl"
    )
    stddevs.append(float(predictions.std()))
    models.append("hello_numerai")
    sizes.append(set_size)

df = pd.DataFrame({"Model": models, "Prediction Stddev": stddevs, "Feature Set": sizes})
plt.figure(figsize=(20, 5))
sns.barplot(x="Model", y="Prediction Stddev", hue="Feature Set", data=df)
plt.show()
