from tensorflow import keras


class Autoencoder(keras.Model):
    def __init__(self, n_features, latent_space_size, depth):
        super(Autoencoder, self).__init__()
        self.n_features = n_features
        if depth == "shallow":
            self.encoder = keras.Sequential(
                [
                    keras.layers.Dense(
                        n_features, activation="relu", name="encoder_input"
                    ),
                    keras.layers.Dense(
                        latent_space_size, activation="relu", name="latent_space"
                    ),
                ]
            )
            self.decoder = keras.Sequential(
                [
                    keras.layers.Dense(
                        n_features, activation="sigmoid", name="decoder_output"
                    )
                ]
            )
        elif depth == "deep":
            self.encoder = keras.Sequential(
                [
                    keras.layers.Dense(
                        n_features, activation="relu", name="encoder_input"
                    ),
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
        elif depth == "deepest":
            self.encoder = keras.Sequential(
                [
                    keras.layers.Dense(
                        n_features, activation="relu", name="encoder_input"
                    ),
                    keras.layers.Dense(
                        n_features // 2, activation="relu", name="encoder_hidden1"
                    ),
                    keras.layers.Dense(
                        n_features // 4, activation="relu", name="encoder_hidden2"
                    ),
                    keras.layers.Dense(
                        latent_space_size, activation="relu", name="latent_space"
                    ),
                ]
            )
            self.decoder = keras.Sequential(
                [
                    keras.layers.Dense(
                        n_features // 4, activation="relu", name="decoder_hidden1"
                    ),
                    keras.layers.Dense(
                        n_features // 2, activation="relu", name="decoder_hidden2"
                    ),
                    keras.layers.Dense(
                        n_features, activation="sigmoid", name="decoder_output"
                    ),
                ]
            )
        else:
            raise Exception(f"Unknown depth: {depth}")

    def call(self, x):
        x.set_shape((None, self.n_features))
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
