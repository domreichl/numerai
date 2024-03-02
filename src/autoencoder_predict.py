import numpy as np
import pandas as pd
from tensorflow import keras

from utils.config import Config


prod = False
cfg = Config()
batch_size = 512
latest_era = 1098
latent_space_size = 128
data_dir = cfg.data_dir / "numpy"
models_dir = cfg.models_dir / "autoencoders" / cfg.feature_set
results_dir = cfg.results_dir / "autoenc" / cfg.feature_set
if prod:
    depth = "deep"
    suffix = f"prod_{depth}_{latent_space_size}_bs{batch_size}"
    model = keras.models.load_model(models_dir / suffix)
    dfs = []
    for era in range(1, latest_era + 1):
        print("Processing era", era)
        infile = f"era_{str(era).zfill(4)}.npy"
        enc = model.encoder(np.load(data_dir / infile))
        dfs.append(pd.DataFrame(enc).assign(era=era))
    dfs = pd.concat(dfs)
    dfs.to_parquet(results_dir / f"{suffix}.parquet", index=False)
    dfs.drop(columns=["era"], inplace=True)
    zero_cols = list(dfs.columns[dfs.mean() == 0])
    with open(results_dir / f"zerocols_{suffix}.txt", "w") as f:
        [f.write(f"{line}\n") for line in zero_cols]
else:
    # WARNING: hardcoding the eras here is problematic downstream -> use split_train_test function instead!
    train_eras = list(range(1, 986))
    test_eras = list(range(990, latest_era + 1))
    for depth in ["deep"]:
        suffix = f"{depth}_{latent_space_size}_bs{batch_size}"
        model = keras.models.load_model(models_dir / suffix)
        for eras, split in zip([train_eras, test_eras], ["train", "test"]):
            dfs = []
            for era in eras:
                print("Processing era", era)
                infile = f"era_{str(era).zfill(4)}.npy"
                enc = model.encoder(np.load(data_dir / infile))
                dfs.append(pd.DataFrame(enc).assign(era=era))
            dfs = pd.concat(dfs)
            dfs.to_parquet(results_dir / f"{split}_{suffix}.parquet", index=False)
            if split == "train":
                dfs.drop(columns=["era"], inplace=True)
                zero_cols = list(dfs.columns[dfs.mean() == 0])
                with open(results_dir / f"zerocols_{suffix}.txt", "w") as f:
                    [f.write(f"{line}\n") for line in zero_cols]
