"""The same training procedure for every model."""
import time

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from .config import BATCH_SIZE, SEED


def set_seed(seed=SEED):
    """Fix Python, NumPy and TensorFlow seeds."""
    keras.utils.set_random_seed(seed)


def class_weights(y):
    """Give more importance to the smaller classes."""
    w = compute_class_weight("balanced", classes=np.unique(y), y=y)
    return dict(enumerate(w))


def train(model, data_train, data_val, lr=1e-3, epochs=30, patience=6, verbose=2):
    """Compile + fit with EarlyStopping and ReduceLROnPlateau. Returns (history, seconds)."""
    X_train, y_train = data_train
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]
    start = time.time()
    history = model.fit(X_train, y_train, validation_data=data_val, epochs=epochs,
                        batch_size=BATCH_SIZE, class_weight=class_weights(y_train),
                        callbacks=callbacks, verbose=verbose)
    return history, time.time() - start
