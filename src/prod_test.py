import pandas as pd

from utils.config import Config
from utils.data import load_live_data


cfg = Config()
predict = pd.read_pickle(cfg.models_dir / "prod/20240229/WISIGERNO_SHX_TE3_T1ST.pkl")
print(predict(load_live_data(cfg.data_dir, cfg.features)))
