import pandas as pd
from numerai_tools.scoring import numerai_corr, correlation_contribution

from utils.config import Config


cfg = Config()
feature_set = "combined"
preds = pd.read_csv(cfg.results_dir / f"ensemble_preds_{feature_set}.csv")
eras = list(preds["era"].unique())

corr, mmc = {}, {}
for target_name in cfg.target_names:
    corr[target_name] = []
    mmc[target_name] = []
    for era in eras:
        preds_era = preds[preds["era"] == era]
        mm_era = preds_era["numerai_meta_model"]
        target_era = preds_era["target_cyrus_v4_20"]
        preds_era = preds_era[[f"ensemble_{target_name}"]]
        corr[target_name].append(float(numerai_corr(preds_era, target_era).iloc[0]))
        mmc[target_name].append(
            float(correlation_contribution(preds_era, mm_era, target_era).iloc[0])
        )

index = pd.Index(eras, name="era")
pd.DataFrame(corr, index=index).to_csv(
    cfg.results_dir / f"ensemble_corr_{feature_set}.csv"
)
pd.DataFrame(mmc, index=index).to_csv(
    cfg.results_dir / f"ensemble_mmc_{feature_set}.csv"
)
