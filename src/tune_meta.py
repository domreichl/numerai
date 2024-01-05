import optuna
import numpy as np
import pandas as pd
from numerai_tools.scoring import numerai_corr, correlation_contribution

from utils.config import Config
from utils.models import train_model
from utils.preprocessing import load_data, split_x_y, process_predictions


cfg = Config()
bins = cfg.era_bins
hparams = cfg.tuning_meta_params

(x_val, y_val), (x_test, y_test) = map(
    split_x_y, load_data(cfg.data_dir, cfg.feature_set, bins)[-2:]
)
ids_to_embargo = pd.concat([y_val["id"], y_test["id"]]).values
preds = process_predictions(cfg.results_dir).reset_index()
preds = preds[~preds["id"].isin(ids_to_embargo)]
x_train = np.array(preds.drop(columns=["id", "target"]))[:, :-2]
y_train = np.array(preds["target"])


def objective(trial) -> tuple[float]:
    hparams = {
        "units": trial.suggest_int("units", 32, 1024),
        "layers": trial.suggest_int("units", 1, 10),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.5),
    }
    model = train_model(x_train, y_train, hparams)
    print(model.summary())
    y_val["prediction"] = model.predict(x_val)
    per_era_corr = y_val.groupby("era").apply(
        lambda x: numerai_corr(x[["prediction"]], x["target"])
    )
    per_era_mmc = y_val.groupby("era").apply(
        lambda x: correlation_contribution(
            x[["prediction"]], x["meta_model"], x["target"]
        )
    )
    return float(per_era_corr.mean()), float(per_era_mmc.mean())


study = optuna.create_study(
    directions=["maximize", "maximize"],
    sampler=optuna.samplers.GridSampler(hparams),
)
study.optimize(objective)
results = study.trials_dataframe()
results = results[["params_" + k for k in hparams.keys()] + ["values_0", "values_1"]]
results.columns = [k for k in hparams.keys()] + ["CORR", "MMC"]
results.sort_values("CORR", ascending=False, inplace=True)
results.to_csv(cfg.results_dir / "meta/tuning.csv", sep=";", index=False)
