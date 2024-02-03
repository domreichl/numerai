from tensorflow import keras


class Autoencoder(keras.Model):
    def __init__(self, n_features, latent_space_size, depth):
        super(Autoencoder, self).__init__()
        self.n_features = n_features
        encoder = [
            keras.layers.Dense(n_features, activation="relu", name="encoder_input")
        ]
        decoder = []
        if depth == "shallow":
            pass
        elif depth == "deep":
            encoder.append(
                keras.layers.Dense(
                    n_features // 2, activation="relu", name="encoder_hidden"
                )
            )
            decoder.append(
                keras.layers.Dense(
                    n_features // 2, activation="relu", name="decoder_hidden"
                )
            )
        else:
            raise Exception(f"Unknown depth: {depth}")
        encoder.append(
            keras.layers.Dense(
                latent_space_size, activation="relu", name="latent_space"
            )
        )
        decoder.append(
            keras.layers.Dense(n_features, activation="sigmoid", name="decoder_output")
        )
        self.encoder = keras.Sequential(encoder)
        self.decoder = keras.Sequential(decoder)

    def call(self, x):
        x.set_shape((None, self.n_features))
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
