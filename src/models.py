"""The architectures compared in the project (Keras)."""
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from .config import ANN_SIZE, CNN_SIZE, TL_SIZE

N_CLASSES = 3
WEIGHTS_URL = ("https://github.com/JonathanCMitchell/mobilenet_v2_keras/releases/download/v1.1/"
               "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_160_no_top.h5")


def data_augmentation():
    """Random changes applied ONLY during training (inactive for predictions)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15, fill_mode="nearest"),
        layers.RandomZoom(0.15, fill_mode="nearest"),
        layers.RandomBrightness(0.15, value_range=(0, 255)),
    ], name="augmentation")


def build_ann_baseline():
    """Simple ANN: 2 hidden Dense layers + Dropout."""
    return keras.Sequential([
        layers.Input(shape=(ANN_SIZE, ANN_SIZE, 3)),
        layers.Rescaling(1 / 255),          # normalisation: 0-255 -> 0-1
        layers.Flatten(),                   # 64 x 64 x 3 -> 12288 values
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(N_CLASSES, activation="softmax"),
    ], name="ann_baseline")


def build_ann_deep(l2=1e-4, dropout=0.4):
    """Deeper ANN with L2, BatchNormalization and Dropout."""
    model = keras.Sequential([
        layers.Input(shape=(ANN_SIZE, ANN_SIZE, 3)),
        layers.Rescaling(1 / 255),
        layers.Flatten(),
    ], name="ann_deep")
    for units in (512, 256, 128):
        model.add(layers.Dense(units, kernel_regularizer=regularizers.l2(l2)))
        model.add(layers.BatchNormalization(momentum=0.9))
        model.add(layers.Activation("relu"))
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))
    return model


def build_cnn(size=CNN_SIZE, filters=(32, 64, 128, 128), dropout=0.4, augment=True):
    """Our own CNN: blocks of (Conv2D + BatchNorm + ReLU + MaxPooling), then Dense."""
    model = keras.Sequential([layers.Input(shape=(size, size, 3))], name="cnn")
    if augment:
        model.add(data_augmentation())
    model.add(layers.Rescaling(1 / 255))
    # feature extraction
    for i, f in enumerate(filters):
        model.add(layers.Conv2D(f, (3, 3), padding="same", use_bias=False, name=f"conv_{i + 1}"))
        model.add(layers.BatchNormalization(momentum=0.9))
        model.add(layers.Activation("relu", name=f"relu_{i + 1}"))
        model.add(layers.MaxPooling2D((2, 2)))
    # classification
    model.add(layers.Flatten())
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))
    return model


def build_transfer(size=TL_SIZE, dropout=0.3):
    """MobileNetV2 pretrained on ImageNet + a small classifier for our 3 classes."""
    try:
        base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                              weights="imagenet")
    except Exception:                       # Keras server not reachable: same weights on GitHub
        path = keras.utils.get_file("mobilenet_v2_160_no_top.h5", WEIGHTS_URL)
        base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                              weights=path)
    base.trainable = False                  # step 1: feature extraction = frozen base

    inputs = keras.Input(shape=(size, size, 3))
    x = data_augmentation()(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)   # MobileNetV2 expects values in [-1, 1]
    x = base(x, training=False)             # keep the BatchNorm statistics of ImageNet
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2"), base


def unfreeze_top(base, from_block="block_13_expand"):
    """Step 2: fine-tuning = unfreeze only the last blocks (BatchNorm stays frozen)."""
    base.trainable = True
    unfreeze = False
    for layer in base.layers:
        if layer.name == from_block:
            unfreeze = True
        layer.trainable = unfreeze and not isinstance(layer, layers.BatchNormalization)
