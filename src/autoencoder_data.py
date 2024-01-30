import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from utils.config import Config


cfg = Config()
assert cfg.feature_set == "all"

scaler = MinMaxScaler()

for file in ["train_int8.parquet", "validation_int8.parquet"]:
    print(f"Processing file {file}")
    df = pd.read_parquet(
        cfg.data_dir / file, columns=["era", "data_type"] + cfg.features
    )
    df = df[df["data_type"] != "test"]
    del df["data_type"]
    for era in df["era"].unique():
        arr = df[df["era"] == era].drop(columns="era").to_numpy()
        scaled = scaler.fit_transform(arr)
        print(f"\tSaving era {era}")
        # TODO: save as parquet instead of npy file
        np.save(cfg.data_dir / f"numpy/era_{era}.npy", scaled)
