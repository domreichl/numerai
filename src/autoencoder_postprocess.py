import pandas as pd

from utils.config import Config
from utils.prediction import process_encodings

prod = False
cfg = Config()
depth = "deepest"
batch_size = 512
latent_space_size = 128
results_dir = cfg.results_dir / "autoenc" / cfg.feature_set
suffix = f"{depth}_{latent_space_size}_bs{batch_size}"
if prod:
    suffix = "prod_" + suffix

with open(results_dir / f"zerocols_{suffix}.txt", "r") as f:
    zero_cols = f.read().splitlines()

if prod:
    full = pd.read_parquet(results_dir / f"{suffix}.parquet")
    full = process_encodings(full, zero_cols)
    full.to_parquet(results_dir / f"{suffix}_post.parquet", index=False)
else:
    train = pd.read_parquet(results_dir / f"train_{suffix}.parquet")
    test = pd.read_parquet(results_dir / f"test_{suffix}.parquet")
    train = process_encodings(train, zero_cols)
    test = process_encodings(test, zero_cols)
    train.to_parquet(results_dir / f"train_{suffix}_post.parquet", index=False)
    test.to_parquet(results_dir / f"test_{suffix}_post.parquet", index=False)
