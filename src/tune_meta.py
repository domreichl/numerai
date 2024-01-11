import optuna
import numpy as np
from numerai_tools.scoring import numerai_corr

from utils.config import Config
from utils.models import train_model, load_model
from utils.preprocessing import process_predictions


def objective(trial) -> float:
    hparams = {
        "units": trial.suggest_int("units", 2, 1024),
        "layers": trial.suggest_int("layers", 1, 10),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.5),
    }
    model = load_model(cfg.models_dir / "meta")
    # model = train_model(x_train, y_train, hparams)
    # print(model.summary())
    # model.save(cfg.models_dir / "meta")
    test["prediction"].iloc[:] = (
        np.argmax(np.squeeze(model.predict(x_test)), axis=-1) / 4
    )
    print(test["prediction"])
    corr = numerai_corr(test[["prediction"]], test["target"])
    return float(corr.mean())


cfg = Config()

preds = process_predictions(
    cfg.base_dir / "predictions.csv", impute_missing=True
).reset_index()
train = preds.sample(frac=0.8, random_state=2)
test = preds[~preds["id"].isin(train["id"])]
bin_values = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
x_train = np.array(train.drop(columns=["id", "target"]))
y_train = (np.array(train["target"])[:, None] == bin_values).astype(np.float32)
x_test = np.array(test.drop(columns=["id", "target"]))

study = optuna.create_study(
    direction="maximize", sampler=optuna.samplers.GridSampler(cfg.tuning_meta_params)
)
study.optimize(objective)
results = study.trials_dataframe()
results = results[["params_" + k for k in cfg.tuning_meta_params.keys()] + ["value"]]
results.columns = [k for k in cfg.tuning_meta_params.keys()] + ["CORR"]
results.sort_values("CORR", ascending=False, inplace=True)
results.to_csv(cfg.results_dir / "tuning_meta.csv", sep=";", index=False)
