import numpy as np
import pandas as pd
from tensorflow import keras

from utils.config import Config


cfg = Config()

data_dir = cfg.data_dir / "numpy"
models_dir = cfg.models_dir / "autoencoders"
results_dir = cfg.results_dir / "autoenc"
train_eras = list(range(1, 984))
test_eras = list(range(988, 1094))

for depth in ["shallow", "deep"]:
    for latent_space_size in [32, 64, 128, 256, 512]:
        model_path = models_dir / f"{depth}_{latent_space_size}"
        model = keras.models.load_model(model_path)
        for eras, split in zip([train_eras, test_eras], ["train", "test"]):
            dfs = []
            for era in eras:
                print("Processing era", era)
                infile = f"era_{str(era).zfill(4)}.npy"
                enc = model.encoder(np.load(data_dir / split / infile))
                dfs.append(pd.DataFrame(enc).assign(era=era))
            outpath = results_dir / f"{split}_{depth}_{latent_space_size}.parquet"
            pd.concat(dfs).to_parquet(outpath, index=False)
