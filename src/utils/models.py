import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path


class StackingNet(keras.models.Model):
    def __init__(self, n_units: int, n_layers: int, dropout_rate: float):
        super().__init__()
        self.hidden_layers = [
            keras.layers.Dense(n_units // 2**i, activation="relu")
            for i in range(n_layers)
        ]
        self.dropout = keras.layers.Dropout(dropout_rate)
        self.out = keras.layers.Dense(5, activation="softmax")

    def call(self, x):
        for layer in self.hidden_layers:
            x = self.dropout(layer(x))
        return self.out(x)


def train_model(x: np.array, y: np.array, cfg: dict) -> StackingNet:
    model = StackingNet(
        cfg["units"],
        cfg["layers"],
        cfg["dropout_rate"],
    )
    model.compile(
        loss="categorical_crossentropy",  # TODO: numerai_corr fn for loss
        optimizer=tf.keras.optimizers.Adam(1e-3),
    )
    model.fit(
        x,
        y,
        validation_split=0.1,
        epochs=100,
        batch_size=32,
        callbacks=[
            keras.callbacks.EarlyStopping(
                "val_loss", patience=5, restore_best_weights=True
            ),
            keras.callbacks.LearningRateScheduler(
                keras.optimizers.schedules.ExponentialDecay(1e-3, 1, 0.96),
            ),
        ],
    )
    return model


def load_model(model_dir: Path) -> StackingNet:
    return keras.models.load_model(model_dir)


# def uptrain_model(model: RNN, x: np.array, y: np.array, epochs: int) -> None:
#     model.fit(x, y, epochs=epochs, batch_size=32, class_weight=compute_class_weights(y))


# def predict(model: RNN, x: np.array) -> np.array:
#     return np.squeeze(np.int32(model.predict(x) > 0.5))


# def save_model(model: RNN) -> None:
#     model.save(get_ckpt_dir())


# def get_ckpt_dir() -> Path:
#     return get_root_dir() / "ckpt"
