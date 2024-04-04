import pandas as pd

from utils.config import Config
from utils.data import load_live_data


cfg = Config()
predict = pd.read_pickle(cfg.models_dir / "prod/20240404/WISIGERNO_TE5_SKIP.pkl")
submission = predict(load_live_data(cfg.data_dir, cfg.features))
assert submission.index.name == "id"
assert submission.columns[0] == "prediction"
assert len(submission.columns) == 1
print(submission)
