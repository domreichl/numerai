import pandas as pd

from utils.config import Config
from utils.evaluation import (
    generate_predictions,
    ensemble_predictions,
    evaluate_predictions,
)
from utils.preprocessing import load_data, split_x_y


cfg = Config()
x_test, y_test = split_x_y(load_data("test", cfg.data_dir, cfg.features))

predictions = [
    generate_predictions(
        x_test, cfg.results_dir / f"base_{cfg.features}_{cfg.era_bins}bins/lgb{i}.txt"
    )
    for i in range(cfg.era_bins)
]
y_test["prediction"] = ensemble_predictions(predictions, y_test)
metrics = evaluate_predictions(y_test)
df = pd.DataFrame(metrics, index=[0]).assign(
    model="BaseEnsemblePctRank", features=cfg.features, era_bins=cfg.era_bins
)
print(df)

if cfg.eval_file_path.exists():
    df = pd.concat([pd.read_csv(cfg.eval_file_path), df])
df.to_csv(cfg.eval_file_path, index=False)
