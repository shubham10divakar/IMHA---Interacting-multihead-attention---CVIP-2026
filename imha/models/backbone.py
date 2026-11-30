"""Residual-SE multi-scale CNN backbone (paper Eq. 1, ~1.23M parameters).

Four residual stages (32, 64, 128, 256 channels; strides 2, 2, 2, 1). The last stage
uses dilation 2 to enlarge the receptive field without further downsampling.
Stage-2 and stage-3 maps are resized to the stage-4 resolution and concatenated,
giving a 28x28x448 map for a 224x224 input (N = 784 tokens).
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers


@keras.saving.register_keras_serializable(package="imha")
class SEBlock(layers.Layer):
    def __init__(self, filters: int, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.filters, self.reduction = filters, reduction
        self.pool = layers.GlobalAveragePooling2D()
        self.fc1 = layers.Dense(max(filters // reduction, 1), activation="relu")
        self.fc2 = layers.Dense(filters, activation="sigmoid")

    def call(self, x):
        s = self.fc2(self.fc1(self.pool(x)))
        return x * s[:, None, None, :]

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "reduction": self.reduction}


@keras.saving.register_keras_serializable(package="imha")
class ResidualBlock(layers.Layer):
    def __init__(self, filters: int, stride: int = 1, dilation: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.filters, self.stride, self.dilation = filters, stride, dilation
        self.conv1 = layers.Conv2D(filters, 3, strides=stride, padding="same", dilation_rate=dilation)
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(filters, 3, padding="same", dilation_rate=dilation)
        self.bn2 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.se = SEBlock(filters)
        self.skip = None

    def build(self, input_shape):
        if input_shape[-1] != self.filters or self.stride != 1:
            self.skip = layers.Conv2D(self.filters, 1, strides=self.stride)

    def call(self, x, training=False):
        identity = x if self.skip is None else self.skip(x)
        out = self.relu(self.bn1(self.conv1(x), training=training))
        out = self.se(self.bn2(self.conv2(out), training=training))
        return self.relu(out + identity)

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "stride": self.stride, "dilation": self.dilation}


@keras.saving.register_keras_serializable(package="imha")
class OptimizedBackbone(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.block1 = ResidualBlock(32, stride=2, name="stage1")
        self.block2 = ResidualBlock(64, stride=2, name="stage2")
        self.block3 = ResidualBlock(128, stride=2, name="stage3")
        self.block4 = ResidualBlock(256, stride=1, dilation=2, name="stage4")

    def call(self, x, training=False):
        f1 = self.block1(x, training=training)
        f2 = self.block2(f1, training=training)
        f3 = self.block3(f2, training=training)
        f4 = self.block4(f3, training=training)
        size = tf.shape(f4)[1:3]
        f2_up = tf.cast(tf.image.resize(f2, size), f4.dtype)
        f3_up = tf.cast(tf.image.resize(f3, size), f4.dtype)
        return tf.concat([f2_up, f3_up, f4], axis=-1)
