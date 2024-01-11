import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from utils.config import Config
from utils.preprocessing import load_predictions, process_predictions

cfg = Config()

preds = process_predictions(
    load_predictions(cfg.base_dir / "train_predictions.csv"), impute_missing=True
).reset_index()

x_train = np.array(preds.drop(columns=["id", "target"]))
y_train = np.array(preds["target"])

model = LinearRegression()
model.fit(x_train, y_train)
joblib.dump(model, cfg.meta_dir / "linear_regression.joblib")

model = XGBRegressor()
model.fit(x_train, y_train)
joblib.dump(model, cfg.meta_dir / "xgbr.joblib")
