import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from utils.config import Config
from models.autoencoder import Autoencoder


def sample_batch_from_era(path, batch_size):
    array = np.load(path.numpy().decode("utf-8"))
    batch = array[np.random.choice(np.arange(array.shape[0]), batch_size)]
    X = tf.convert_to_tensor(np.squeeze(batch), tf.float32)
    return X, X


def build_dataset(data_paths, batch_size, shuffle=True):
    dataset = tf.data.Dataset.from_tensor_slices(data_paths)
    dataset = dataset.map(
        lambda x: tf.py_function(
            func=lambda path: sample_batch_from_era(path, batch_size),
            inp=[x],
            Tout=[tf.float32, tf.float32],
        )
    ).prefetch(buffer_size=tf.data.AUTOTUNE)
    if shuffle:
        dataset = dataset.shuffle(buffer_size=80)
    return dataset


cfg = Config()
data_dir = str(cfg.data_dir / "numpy/train")
eras = list(range(1, 984))
split = int(len(eras) * 0.9)
train_data_paths = [data_dir + f"/era_{str(era).zfill(4)}.npy" for era in eras[:split]]
val_data_paths = [data_dir + f"/era_{str(era).zfill(4)}.npy" for era in eras[split:]]

epochs = 100
batch_size = 512
latent_space_size = 128
outfile = cfg.results_dir / "autoenc/training.csv"

for depth in ["deep", "deepest"]:
    model = Autoencoder(863, latent_space_size, depth)
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(
        epochs=epochs,
        x=build_dataset(train_data_paths, batch_size),
        validation_data=build_dataset(val_data_paths, batch_size, shuffle=False),
        callbacks=[
            keras.callbacks.EarlyStopping(
                "val_loss", patience=3, restore_best_weights=True
            ),
            keras.callbacks.LearningRateScheduler(
                keras.optimizers.schedules.ExponentialDecay(1e-3, 1, 0.98)
            ),
        ],
    )
    model.save(
        cfg.models_dir
        / f"autoencoders/{cfg.feature_set}/{depth}_{latent_space_size}_bs{batch_size}"
    )
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    df = pd.DataFrame(
        {
            "features": cfg.feature_set,
            "depth": depth,
            "latent_space_size": latent_space_size,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "actual_epochs": len(loss),
            "avg_mse": round(np.mean(loss), 4),
            "min_mse": round(np.min(loss), 4),
            "avg_val_mse": round(np.mean(val_loss), 4),
            "min_val_mse": round(np.min(val_loss), 4),
        },
        index=[0],
    )
    if outfile.exists():
        df = pd.concat([pd.read_csv(outfile), df])
    df.to_csv(outfile, index=False)
