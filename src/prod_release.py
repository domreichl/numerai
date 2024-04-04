import sys, csv, json, cloudpickle
import pandas as pd
import lightgbm as lgb
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler

assert sys.version_info.major == 3
assert sys.version_info.minor == 10
assert cloudpickle.__version__ == "2.2.1"

DATA_DIR = "/home/dom/Projects/numerai/v4.3"
FEATURE_SET = "shatteredx"
PROD_DIR = "/home/dom/Projects/numerai/models/prod/20240404"
TARGET_NAMES = ["xerxes", "rowan", "charlie", "alpha", "cyrus"]
MODEL_NAME = f"WISIGERNO_TE{len(TARGET_NAMES)}_SKIP"

if FEATURE_SET in ["small", "medium", "all"]:
    with open(f"{DATA_DIR}/features.json") as feature_file:
        feature_metadata = json.load(feature_file)
        FEATURES = list(feature_metadata["feature_sets"][FEATURE_SET])
else:
    with open(f"{DATA_DIR}/features_{FEATURE_SET}.csv") as feature_file:
        FEATURES = [row[0] for row in csv.reader(feature_file)]

# with open(f"{PROD_DIR}/zerocols_prod_deep_128_bs512.txt", "r") as f:
#     ZERO_COLS = [int(col) for col in f.read().splitlines()]

# base_models = [
#     lgb.Booster(model_file=f"{PROD_DIR}/lgb{i}_cyrus.txt") for i in ERA_BINS
# ]
# autoencoder = keras.models.load_model(f"{PROD_DIR}/autoencoder.keras")


models = [lgb.Booster(model_file=f"{PROD_DIR}/lgb_{tn}.txt") for tn in TARGET_NAMES]


def predict(live_features: pd.DataFrame) -> pd.DataFrame:
    # features = MinMaxScaler().fit_transform(live_features[FEATURES].to_numpy())
    # latent_space = autoencoder(features)
    # features = pd.DataFrame(latent_space).drop(columns=ZERO_COLS)
    # features = features.rank(pct=True)
    # features = features.apply(lambda col: pd.cut(col, bins=5, labels=list(range(5))))
    # features = features.astype(int)
    # live_preds = pd.DataFrame(
    #     {i: model.predict(features) for i, model in enumerate(base_models)}
    # )
    # live_preds["prediction"] = live_preds.rank(pct=True).mean(axis=1)
    # live_preds.index = live_features.index
    # submission = live_preds[["prediction"]]

    live_preds = pd.DataFrame(
        {i: model.predict(live_features[FEATURES]) for i, model in enumerate(models)}
    )
    live_preds["prediction"] = live_preds.rank(pct=True).mean(axis=1)
    live_preds.index = live_features.index
    submission = live_preds[["prediction"]]

    # for i, model_lst in enumerate(models):
    #     preds = (
    #         pd.DataFrame(
    #             {
    #                 j: model.predict(live_features[FEATURES])
    #                 for j, model in enumerate(model_lst)
    #             }
    #         )
    #         .rank(pct=True)
    #         .mean(axis=1)
    #     )
    #     if i == 0:
    #         ensemble = preds.reset_index(name=i)
    #     else:
    #         ensemble[i] = preds
    # ensemble["prediction"] = ensemble.rank(pct=True).mean(axis=1)
    # ensemble.index = live_features.index
    # submission = ensemble[["prediction"]]
    return submission


with open(f"{PROD_DIR}/{MODEL_NAME}.pkl", "wb") as file:
    cloudpickle.dump(predict, file)
