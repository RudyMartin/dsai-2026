"""The minifig classifier: a pretrained MobileNetV2 that already 'knows' shapes and
colours, plus a small new layer that learns our 5 classes (transfer learning).

Recipe from the 2024 camp notebook; augmentation and pixel scaling are layers inside
the model, so the saved model takes plain photos (0-255) everywhere it is used.
"""
import keras
from keras import layers

from .paths import CLASSES


def build_model(weights="imagenet", size: int = 224, alpha: float = 1.0, seed: int = 42) -> keras.Model:
    inputs = keras.Input(shape=(size, size, 3))
    # Each random layer gets its own seed; the seed makes augmentation and dropout repeatable.
    x = layers.RandomFlip("horizontal", seed=seed)(inputs)            # only active while training
    x = layers.RandomRotation(0.05, fill_mode="constant", fill_value=255.0, seed=seed + 1)(x)
    x = layers.RandomZoom(0.1, fill_mode="constant", fill_value=255.0, seed=seed + 2)(x)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)                     # 0..255 -> -1..1, as MobileNetV2 expects
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                          weights=weights, alpha=alpha)
    base.trainable = False                                            # keep what it already learned
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5, seed=seed + 3)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="minifig_sorter")
    model.compile(optimizer=keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
