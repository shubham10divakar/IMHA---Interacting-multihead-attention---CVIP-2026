"""ImageNet-pretrained keras.applications baselines (DenseNet / ResNet / ConvNeXt / ...).

Used for the hard-class comparison (paper Table 3). Inputs are RGB in [0, 1] like
IMHA; each architecture's own `preprocess_input` is applied inside the model.
"""
from __future__ import annotations

import keras
from keras import layers

_ARCHS = {
    "DenseNet121": ("densenet", "DenseNet121"),
    "DenseNet169": ("densenet", "DenseNet169"),
    "DenseNet201": ("densenet", "DenseNet201"),
    "ResNet50": ("resnet", "ResNet50"),
    "ResNet101": ("resnet", "ResNet101"),
    "ResNet50V2": ("resnet_v2", "ResNet50V2"),
    "InceptionV3": ("inception_v3", "InceptionV3"),
    "MobileNetV2": ("mobilenet_v2", "MobileNetV2"),
    "EfficientNetB0": ("efficientnet", "EfficientNetB0"),
    "ConvNeXtTiny": ("convnext", "ConvNeXtTiny"),
    "ConvNeXtSmall": ("convnext", "ConvNeXtSmall"),
}


def build_keras_app(num_classes: int, image_size: int, arch: str = "DenseNet201", weights: str | None = "imagenet",
                    dropout: float = 0.5, trainable: bool = True) -> keras.Model:
    if arch not in _ARCHS:
        raise ValueError(f"Unknown keras_app.arch {arch!r}; choose from {sorted(_ARCHS)}")
    module_name, ctor_name = _ARCHS[arch]
    module = getattr(keras.applications, module_name)
    ctor = getattr(keras.applications, ctor_name)

    inp = keras.Input((image_size, image_size, 3), name="image")
    x = layers.Rescaling(255.0)(inp)
    x = layers.Lambda(module.preprocess_input, name="preprocess")(x)
    base = ctor(include_top=False, weights=weights, input_shape=(image_size, image_size, 3))
    base.trainable = trainable
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, dtype="float32", name="classifier")(x)
    return keras.Model(inp, out, name=f"{arch}_baseline")
