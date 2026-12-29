"""Grad-CAM: show which part of the leaf the model looked at."""
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras


def _split_layers(model):
    """Separate the convolution part (features) from the classification part (head)."""
    layers = [l for l in model.layers if not isinstance(l, keras.layers.InputLayer)]
    # last layer that still returns feature maps (batch, height, width, channels)
    last = max(i for i, l in enumerate(layers)
               if isinstance(l, keras.Model) and l.name != "augmentation"
               or l.name.startswith("relu_"))
    return layers[:last + 1], layers[last + 1:]


def gradcam(model, image, class_index=None):
    """image: (h, w, 3) RGB 0-255. Returns a heatmap (h, w) between 0 and 1."""
    features, head = _split_layers(model)
    x = tf.convert_to_tensor(image[None].astype("float32"))
    for layer in features:
        x = layer(x, training=False)
    with tf.GradientTape() as tape:
        tape.watch(x)
        out = x
        for layer in head:
            out = layer(out, training=False)
        if class_index is None:
            class_index = int(tf.argmax(out[0]))
        score = tf.math.log(out[:, class_index] + 1e-8)
    grads = tape.gradient(score, x)                       # influence of each feature map
    weights = tf.reduce_mean(grads, axis=(1, 2))          # one weight per feature map
    cam = tf.nn.relu(tf.reduce_sum(x * weights[:, None, None, :], axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cv2.resize(cam, (image.shape[1], image.shape[0]))


def overlay(image, cam, alpha=0.4):
    """Put the heatmap on top of the image."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8((1 - alpha) * image + alpha * heat)
