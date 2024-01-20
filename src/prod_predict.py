import json, sys, cloudpickle
import pandas as pd
import lightgbm as lgb

# from utils.config import Config
# cfg = Config()
# print(cfg.prod_dir)
# print(cfg.era_bins)
# print(cfg.target_names)
# print(cfg.model_name)
# print(cfg.data_dir)
# print(cfg.feature_set)
# from utils.data import load_live_data

assert sys.version_info.major == 3
assert sys.version_info.minor == 9
assert cloudpickle.__version__ == "2.2.1"
assert pd.__version__ == "1.5.3"

DATA_DIR = "/home/dom/Projects/numerai/v4.3"
FEATURE_SET = "medium"
PROD_DIR = "/home/dom/Projects/numerai/models/prod/20240120"
ERA_BINS = 6
TARGET_NAMES = ["xerxes", "caroline", "echo"]
MODEL_NAME = "WISIGERNO_TE3"

with open(f"{DATA_DIR}/features.json") as feature_file:
    feature_metadata = json.load(feature_file)
FEATURES = list(feature_metadata["feature_sets"][FEATURE_SET])

# targets_first
models = [
    [lgb.Booster(model_file=f"{PROD_DIR}/lgb{i}_{tn}.txt") for tn in TARGET_NAMES]
    for i in range(ERA_BINS)
]

# bins_first
# models = [
#     [lgb.Booster(model_file=f"{PROD_DIR}/lgb{i}_{tn}.txt") for i in range(ERA_BINS)]
#     for tn in TARGET_NAMES
# ]


def predict(live_features: pd.DataFrame) -> pd.DataFrame:
    for i, model_lst in enumerate(models):
        preds = (
            pd.DataFrame(
                {
                    j: model.predict(live_features[FEATURES])
                    for j, model in enumerate(model_lst)
                }
            )
            .rank(pct=True)
            .mean(axis=1)
        )
        if i == 0:
            ensemble = preds.reset_index(name=i)
        else:
            ensemble[i] = preds
    ensemble["prediction"] = ensemble.rank(pct=True).mean(axis=1)
    ensemble.index = live_features.index
    submission = ensemble[["prediction"]]
    return submission


# print(predict(load_live_data(cfg.data_dir, cfg.features)))

with open(f"{PROD_DIR}/{MODEL_NAME}.pkl", "wb") as file:
    file.write(cloudpickle.dumps(predict))
