import argparse
import tensorflow as tf

def build_mlp():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

def build_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

def main():
    parser = argparse.ArgumentParser(description="Train an MNIST digit classifier.")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="mlp",
                        help="Choose MLP (default) or CNN.")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    if args.model == "cnn":
        x_train = x_train[..., tf.newaxis]
        x_test = x_test[..., tf.newaxis]
        model = build_cnn()
    else:
        model = build_mlp()

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    model.fit(x_train, y_train, epochs=args.epochs,
              batch_size=128, validation_split=0.1)

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    model.save("digit_model.keras")
    print("Saved trained model to digit_model.keras")

if __name__ == "__main__":
    main()
