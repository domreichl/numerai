from autogluon.tabular import TabularPredictor

from utils.config import Config
from utils.data import get_tuning_data
from utils.prediction import evaluate_predictions


SKIP_N_ERAS = 500  # TODO: tune!
FEATURE_SET = "shatteredx"
QUALITY = "high_quality"  # "medium_quality"  # ["medium_quality", "good_quality", "high_quality", "best_quality"] # TODO: tune!
TIME_LIMIT = 6 * 60 * 60

cfg = Config(skip_n_eras=SKIP_N_ERAS, feature_set=FEATURE_SET)
x_train, y_train, x_test, y_test = get_tuning_data(cfg)
x_train["target"] = y_train["target"]
x_test["target"] = y_test["target"]

# predictor = TabularPredictor(label="target", problem_type="regression")
# predictor.fit(presets=QUALITY, time_limit=TIME_LIMIT, train_data=x_train)
predictor = TabularPredictor.load(path=cfg.root_dir / "AutogluonModels/medium_quality")

print("\nSUMMARY")
print(predictor.fit_summary(show_plot=True))
exit()
# print("\nLEADERBOARD")
# print(predictor.leaderboard(x_test))
print("\nMODELS")
print(predictor.model_names())
print("\nBEST")
print(predictor.model_best)

preds = predictor.predict(x_test)
print("\nPREDS")
print(y_test.assign(prediction=preds))
metrics = evaluate_predictions(y_test.assign(prediction=preds))
print("\nMETRICS")
print(metrics)
