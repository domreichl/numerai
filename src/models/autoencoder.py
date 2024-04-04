from tensorflow import keras


class Autoencoder(keras.Model):
    def __init__(self, n_features, latent_space_size):
        super(Autoencoder, self).__init__()
        self.n_features = n_features
        self.encoder = keras.Sequential(
            [
                keras.layers.Dense(n_features, activation="relu", name="encoder_input"),
                keras.layers.Dense(
                    n_features // 2, activation="relu", name="encoder_hidden"
                ),
                keras.layers.Dense(
                    latent_space_size, activation="relu", name="latent_space"
                ),
            ]
        )
        self.decoder = keras.Sequential(
            [
                keras.layers.Dense(
                    n_features // 2, activation="relu", name="decoder_hidden"
                ),
                keras.layers.Dense(
                    n_features, activation="sigmoid", name="decoder_output"
                ),
            ]
        )

    def call(self, x):
        x.set_shape((None, self.n_features))
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
