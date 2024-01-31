import pandas as pd

from utils.config import Config

cfg = Config()
depth = "deep"
latent_space_size = 128
batch_size = 1024
results_dir = cfg.results_dir / "autoenc"
suffix = f"{depth}_{latent_space_size}_bs{batch_size}.parquet"

train = pd.read_parquet(results_dir / f"train_{suffix}")
test = pd.read_parquet(results_dir / f"test_{suffix}")

non_zero_cols = list(
    train.drop(columns=["era"]).columns[(train.drop(columns=["era"]).mean() != 0)]
)
print(f"Keeping {len(non_zero_cols)} of {latent_space_size} encoded features.")


def process_encodings(df: pd.DataFrame, n_bins=5) -> pd.DataFrame:
    # df = df.groupby("era").rank(pct=True).assign(era=df["era"])  ## binned
    df = df.drop(columns="era").rank(pct=True).assign(era=df["era"])  ## binned2
    df = (
        df.drop(columns=["era"])
        .apply(lambda col: pd.cut(col, bins=n_bins, labels=list(range(n_bins))))
        .assign(era=df["era"])
    )
    return df


train = process_encodings(train[["era"] + non_zero_cols])
test = process_encodings(test[["era"] + non_zero_cols])

train.to_parquet(results_dir / f"train_binned2_{suffix}", index=False)
test.to_parquet(results_dir / f"test_binned2_{suffix}", index=False)
