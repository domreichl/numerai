from models.boosting import load_boosting_model, predict_boosting_model
from utils.config import Config
from utils.data import load_test_data, split_x_y


cfg = Config()
x_test, y_test = split_x_y(load_test_data(cfg.data_dir, cfg.features, cfg.targets))
y_test = y_test[["id", "era", "numerai_meta_model", "target_cyrus_v4_20"]].rename(
    columns={"target_cyrus_v4_20": "target"}
)

for tn in cfg.all_target_names:
    model = load_boosting_model(cfg.model_type, cfg.base_dir, tn)
    preds = predict_boosting_model(model, cfg.model_type, x_test)
    y_test[f"pred_{cfg.model_type}_{tn}"] = preds
    print(y_test.head())
    y_test.to_csv(cfg.base_dir / "y_pred.csv", index=False)
