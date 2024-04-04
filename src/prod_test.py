import pandas as pd

from utils.config import Config
from utils.data import load_live_data


cfg = Config()
predict = pd.read_pickle(cfg.models_dir / "prod/20240329/WISIGERNO_TE4_NEW.pkl")
print(predict(load_live_data(cfg.data_dir, cfg.features)))
