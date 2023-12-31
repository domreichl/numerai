import json
import numpy as np
import pandas as pd

from utils.config import Config


def load_data() -> tuple[pd.DataFrame]:
    cfg = Config()
    with open(cfg.data_dir / "features.json") as feature_file:
        feature_metadata = json.load(feature_file)
    feature_set = feature_metadata["feature_sets"][cfg.feature_set]
    columns = ["era", "target"] + feature_set
    df = pd.concat(
        [
            pd.read_parquet(cfg.data_dir / fn, columns=columns)
            for fn in ["train_int8.parquet", "validation_int8.parquet"]
        ]
    )
    val_test_eras = df["era"].unique()[::9]
    val_eras = val_test_eras[::2]
    test_eras = val_test_eras[~np.isin(val_test_eras, val_eras)]
    train = df[~df["era"].isin(val_test_eras)]
    val = df[df["era"].isin(val_eras)]
    test = df[df["era"].isin(test_eras)]
    print(
        f"Era split info:"
        f"total {df['era'].nunique()} | "
        f"train {train['era'].nunique()} | "
        f"val {val['era'].nunique()} | "
        f"test {test['era'].nunique()}"
    )
    return train, val, test


train, val, test = load_data()
