import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from utils.config import Config


class Autoencoder(keras.Model):
    def __init__(self, n_features, latent_space_size, depth):
        super(Autoencoder, self).__init__()
        self.n_features = n_features
        encoder = [keras.layers.Dense(n_features, activation="relu")]
        decoder = []
        if depth == "shallow":
            pass
        elif depth == "deep":
            encoder.append(keras.layers.Dense(n_features // 2, activation="relu"))
            decoder.append(keras.layers.Dense(n_features // 2, activation="relu"))
        else:
            raise Exception(f"Unknown depth: {depth}")
        encoder.append(keras.layers.Dense(latent_space_size, activation="relu"))
        decoder.append(keras.layers.Dense(n_features, activation="sigmoid"))
        self.encoder = keras.Sequential(encoder)
        self.decoder = keras.Sequential(decoder)

    def call(self, x):
        x.set_shape((None, self.n_features))
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def sample_batch_from_era(path, batch_size):
    array = np.load(path.numpy().decode("utf-8"))
    batch = array[np.random.choice(np.arange(array.shape[0]), batch_size)]
    X = tf.convert_to_tensor(np.squeeze(batch), tf.float32)
    return X, X


def build_dataset(data_paths, batch_size):
    return (
        tf.data.Dataset.from_tensor_slices(data_paths)
        .map(
            lambda x: tf.py_function(
                func=lambda path: sample_batch_from_era(path, batch_size),
                inp=[x],
                Tout=[tf.float32, tf.float32],
            )
        )
        .shuffle(buffer_size=100)
        .prefetch(buffer_size=tf.data.AUTOTUNE)
    )


cfg = Config()
data_dir = str(cfg.data_dir / "numpy/train")
eras = list(range(1, 984))
split = int(len(eras) * 0.8)
train_data_paths = [data_dir + f"/era_{str(era).zfill(4)}.npy" for era in eras[:split]]
val_data_paths = [data_dir + f"/era_{str(era).zfill(4)}.npy" for era in eras[split:]]

# parameters to tune (epochs > 100 only for final models)
epochs = 100
batch_size = 128
latent_space_size = 16  # 32, 64, 128, 256, 512
depth = "shallow"

model = Autoencoder(2376, latent_space_size, depth)
model.compile(optimizer="adam", loss="mse")
history = model.fit(
    epochs=epochs,
    x=build_dataset(train_data_paths, batch_size),
    validation_data=build_dataset(val_data_paths, batch_size),
    callbacks=[
        keras.callbacks.EarlyStopping(
            "val_loss", patience=5, restore_best_weights=True
        ),
        keras.callbacks.LearningRateScheduler(
            keras.optimizers.schedules.ExponentialDecay(1e-3, 1, 0.99)
        ),
    ],
)
model.save(cfg.models_dir / f"autoencoders/hidden1_ls{latent_space_size}")

print("LOSS", history.history["loss"])
print("VAL_LOSS", history.history["val_loss"])

df = pd.DataFrame(
    {
        "batch_size": batch_size,
        "latent_space_size": latent_space_size,
        "depth": depth,
        "epochs": epochs,
        "loss": history.history["loss"],
        "val_loss": history.history["val_loss"],
    },
    index=[0],
)
outfile = cfg.results_dir / "autoencoder_training.csv"
if outfile.exists():
    df = pd.concat([pd.read_csv(outfile), df])
df.to_csv(outfile, index=False)
