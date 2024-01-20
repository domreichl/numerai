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
print("Ensemble method:", cfg.ensemble_method)
if cfg.ensemble_method == "targets_first":
    models = [
        [
            lgb.Booster(model_file=cfg.prod_dir / f"lgb{i}_{tn}.txt")
            for tn in cfg.target_names
        ]
        for i in range(cfg.era_bins)
    ]
elif cfg.ensemble_method == "bins_first":
    models = [
        [
            lgb.Booster(model_file=cfg.prod_dir / f"lgb{i}_{tn}.txt")
            for i in range(cfg.era_bins)
        ]
        for tn in cfg.target_names
    ]
else:
    raise Exception(f"{cfg.ensemble_method} is not a valid ensemble method.")


def predict(live_features: pd.DataFrame) -> pd.DataFrame:
    for i, model_lst in enumerate(models):
        preds = (
            pd.DataFrame(
                {
                    j: model.predict(live_features[cfg.features])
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


print(predict(load_live_data(cfg.data_dir, cfg.features)))

with open(cfg.prod_dir / f"{cfg.model_name}.pkl", "wb") as file:
    file.write(cloudpickle.dumps(predict))
