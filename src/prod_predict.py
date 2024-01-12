import sys, cloudpickle
import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_data, get_feature_set

assert sys.version_info.major == 3
assert sys.version_info.minor == 9
assert cloudpickle.__version__ == "2.2.1"
assert pd.__version__ == "1.5.3"

cfg = Config()
feature_set = get_feature_set(cfg.data_dir, cfg.features)
base_models = [
    lgb.Booster(model_file=cfg.prod_dir / f"lgb{i}.txt") for i in range(cfg.era_bins)
]


def predict(live_features: pd.DataFrame) -> pd.DataFrame:
    live_preds = pd.DataFrame(
        {
            i: model.predict(live_features[feature_set])
            for i, model in enumerate(base_models)
        }
    )
    live_preds["prediction"] = live_preds.rank(pct=True).mean(axis=1)
    live_preds.index = live_features.index
    submission = live_preds[["prediction"]]
    # submission["prediction"] = submission["prediction"].rank(pct=True, method="first")
    return submission


cur_live_features = load_data("live", cfg.data_dir, cfg.features)[feature_set]
submission = predict(cur_live_features)
print(submission)

with open(cfg.prod_dir / "predict.pkl", "wb") as file:
    file.write(cloudpickle.dumps(predict))
