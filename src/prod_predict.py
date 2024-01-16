import sys, cloudpickle
import pandas as pd
import lightgbm as lgb

from utils.config import Config
from utils.data import load_live_data

assert sys.version_info.major == 3
assert sys.version_info.minor == 9
assert cloudpickle.__version__ == "2.2.1"
assert pd.__version__ == "1.5.3"

cfg = Config()
base_models = []
for i in range(cfg.era_bins):
    for target_name in cfg.target_names:
        base_models.append(
            lgb.Booster(model_file=cfg.prod_dir / f"lgb{i}_{target_name}.txt")
        )


def predict(live_features: pd.DataFrame) -> pd.DataFrame:
    live_preds = pd.DataFrame(
        {
            i: model.predict(live_features[cfg.features])
            for i, model in enumerate(base_models)
        }
    )

    # TODO: integrate cfg.target_weights !!

    live_preds["prediction"] = live_preds.rank(pct=True).mean(axis=1)
    live_preds.index = live_features.index
    submission = live_preds[["prediction"]]
    # submission["prediction"] = submission["prediction"].rank(pct=True, method="first")
    return submission


print(predict(load_live_data(cfg.data_dir, cfg.features)))

with open(cfg.prod_dir / "predict.pkl", "wb") as file:
    file.write(cloudpickle.dumps(predict))
