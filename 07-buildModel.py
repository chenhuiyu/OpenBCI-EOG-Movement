"""Legacy 450-sample CNN. Train, validate and test on separate recording files."""

import argparse
import json
from heldout import manifest, digest
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from getDataFromCSV import recording_windows


def make_model(input_shape, n_classes):
    input_layer = keras.layers.Input(input_shape)

    x = keras.layers.Conv1D(filters=32, kernel_size=3, padding="same")(input_layer)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.1)(x)

    x = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.1)(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(20, activation=tf.nn.relu)(x)

    output_layer = keras.layers.Dense(n_classes, activation="softmax")(x)
    return keras.models.Model(inputs=input_layer, outputs=output_layer)


def train(root, validation, test, output, epochs, mode):
    paths = sorted(root.glob("*.csv"))
    if validation == test or validation not in paths or test not in paths:
        raise ValueError(
            "Choose distinct validation and test files from the data directory"
        )
    meta = manifest(paths, validation, test, mode)
    keras.utils.set_random_seed(42)
    parts = [recording_windows(p) for p in paths if p not in (validation, test)]
    x = np.concatenate([r[0] for r in parts])
    y = np.concatenate([r[1] for r in parts])
    vx, vy, *_ = recording_windows(validation)
    if set(y) != set(range(5)) or not len(vy):
        raise ValueError(
            "Need all training classes and a nonempty validation recording"
        )
    output.mkdir(parents=True, exist_ok=False)
    model = make_model((2, 450), 5)
    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            output / "best.keras", monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=25, restore_best_weights=True
        ),
        keras.callbacks.CSVLogger(output / "history.csv"),
    ]
    model.fit(
        x,
        y,
        batch_size=16,
        epochs=epochs,
        validation_data=(vx, vy),
        callbacks=callbacks,
        verbose=2,
    )
    meta["checkpoint"] = digest(output / "best.keras")
    (output / "best.json").write_text(json.dumps(meta, indent=2))
    model = keras.models.load_model(output / "best.keras")
    tx, ty, *_ = recording_windows(test)
    if not len(ty):
        raise ValueError("Empty test recording")
    print(
        "Held-out recording",
        test.name,
        len(ty),
        model.evaluate(tx, ty, return_dict=True, verbose=0),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--validation", type=Path, required=True)
    cli.add_argument("--test", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("outputs/cnn"))
    cli.add_argument("--epochs", type=int, default=200)
    cli.add_argument(
        "--filter", dest="mode", choices=["legacy", "stateful"], required=True
    )
    train(**vars(cli.parse_args()))
