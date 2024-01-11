import optuna
import numpy as np
from numerai_tools.scoring import numerai_corr

from utils.config import Config
from utils.models import train_model
from utils.preprocessing import load_predictions, process_predictions


def objective(trial) -> float:
    hparams = {
        "units": trial.suggest_int("units", 2, 1024),
        "layers": trial.suggest_int("layers", 1, 10),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.5),
    }
    model = train_model(x_train, y_train, hparams)
    print(model.summary())
    model.save(cfg.meta_dir / "stacking_net")
    test["prediction"] = np.argmax(np.squeeze(model.predict(x_test)), axis=-1) / 4
    print(test["prediction"])
    corr = numerai_corr(test[["prediction"]], test["target"])
    return float(corr.mean())


cfg = Config()

preds = process_predictions(
    load_predictions(cfg.base_dir / "train_predictions.csv"), impute_missing=True
).reset_index()
train = preds.sample(frac=0.8, random_state=2)
x_train = np.array(train.drop(columns=["id", "target"]))
bin_values = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
y_train = (np.array(train["target"])[:, None] == bin_values).astype(np.float32)
test = preds[~preds["id"].isin(train["id"])]
x_test = np.array(test.drop(columns=["id", "target"]))
print("Train data shapes:", x_train.shape, y_train.shape)

study = optuna.create_study(
    direction="maximize", sampler=optuna.samplers.GridSampler(cfg.tuning_meta_params)
)
study.optimize(objective)
results = study.trials_dataframe()
results = results[["params_" + k for k in cfg.tuning_meta_params.keys()] + ["value"]]
results.columns = [k for k in cfg.tuning_meta_params.keys()] + ["CORR"]
results.sort_values("CORR", ascending=False, inplace=True)
results.to_csv(cfg.results_dir / "tuning_meta.csv", sep=";", index=False)
