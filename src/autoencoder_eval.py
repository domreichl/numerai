import numpy as np
import pandas as pd
from tensorflow import keras

from utils.config import Config


cfg = Config()
results = []
batch_size = 512
latent_space_size = 128
data_dir = cfg.data_dir / "numpy/test"
models_dir = cfg.models_dir / "autoencoders" / cfg.feature_set
results_dir = cfg.results_dir / "autoenc" / cfg.feature_set
test_eras = list(range(990, 1096))

for depth in ["shallow", "deep", "deepest"]:
    model_path = models_dir / f"{depth}_{latent_space_size}_bs{batch_size}"
    model = keras.models.load_model(model_path)
    mse_lst = []
    for era in test_eras:
        print("Evaluating era", era)
        infile = f"era_{str(era).zfill(4)}.npy"
        features = np.load(data_dir / infile)
        predictions = model.predict(features)
        assert features.shape == predictions.shape
        mse_lst.append(np.mean((features - predictions) ** 2))
    results.append(
        pd.DataFrame(
            {
                "feature": cfg.feature_set,
                "depth": depth,
                "latent_space_size": latent_space_size,
                "batch_size": batch_size,
                "mse": round(np.mean(mse_lst), 4),
            },
            index=[0],
        )
    )
    print(pd.concat(results, ignore_index=True))

pd.concat(results).to_csv(results_dir / "evaluation.csv", index=False)
