import sys, json, cloudpickle
import pandas as pd
import lightgbm as lgb
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler

assert sys.version_info.major == 3
assert sys.version_info.minor == 10
assert cloudpickle.__version__ == "2.2.1"

DATA_DIR = "/home/dom/Projects/numerai/v4.3"
FEATURE_SET = "all"
PROD_DIR = "/home/dom/Projects/numerai/models/prod/20240203"
ERA_BINS = 6
MODEL_NAME = "WISIGERNO_AUTOENC"

with open(f"{DATA_DIR}/features.json") as feature_file:
    feature_metadata = json.load(feature_file)
    FEATURES = list(feature_metadata["feature_sets"][FEATURE_SET])

with open(f"{PROD_DIR}/zerocols_prod_deep_128_bs512.txt", "r") as f:
    ZERO_COLS = [int(col) for col in f.read().splitlines()]


base_models = [
    lgb.Booster(model_file=f"{PROD_DIR}/lgb{i}_cyrus.txt") for i in range(ERA_BINS)
]
autoencoder = keras.models.load_model(f"{PROD_DIR}/autoencoder.keras")


def predict(live_features: pd.DataFrame) -> pd.DataFrame:
    features = MinMaxScaler().fit_transform(live_features[FEATURES].to_numpy())
    latent_space = autoencoder(features)
    features = pd.DataFrame(latent_space).drop(columns=ZERO_COLS)
    features = features.rank(pct=True)
    features = features.apply(lambda col: pd.cut(col, bins=5, labels=list(range(5))))
    features = features.astype(int)
    live_preds = pd.DataFrame(
        {i: model.predict(features) for i, model in enumerate(base_models)}
    )
    live_preds["prediction"] = live_preds.rank(pct=True).mean(axis=1)
    live_preds.index = live_features.index
    submission = live_preds[["prediction"]]
    return submission


with open(f"{PROD_DIR}/{MODEL_NAME}.pkl", "wb") as file:
    cloudpickle.dump(predict, file)
