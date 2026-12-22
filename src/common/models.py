"""
Model builders used across experiments.

Mirrors the model families used in Ovi, M.S.I., "Performance Characterization of
Distributed Deep Learning Strategies: A Quantitative Evaluation of DDP, FSDP, and
Parameter Server Architectures on GPU Clusters," arXiv:2505.12832, 2025.

Experiment 1 (DDP vs FSDP):  VGG16, EfficientNet_V2 (S), ConvNeXt_Large  -> CIFAR-10
Experiment 2 (Parameter Server): ResNet50, DenseNet121, VGG16            -> MNIST

All models come from torchvision.models so there is nothing custom to debug;
only the classifier head is replaced to match the number of classes of the
target dataset, and the first conv layer is patched where needed so that
single-channel MNIST images can be fed through ImageNet-style backbones.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm


def _patch_first_conv_for_grayscale(model: nn.Module, first_conv_name: str) -> None:
    """Replace a model's first conv layer so it accepts 1-channel input (MNIST)."""
    module_path = first_conv_name.split(".")
    parent = model
    for name in module_path[:-1]:
        parent = getattr(parent, name)
    old_conv: nn.Conv2d = getattr(parent, module_path[-1])
    new_conv = nn.Conv2d(
        in_channels=1,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )
    setattr(parent, module_path[-1], new_conv)


def build_vgg16(num_classes: int, grayscale: bool = False) -> nn.Module:
    model = tvm.vgg16(weights=None)
    model.classifier[6] = nn.Linear(4096, num_classes)
    if grayscale:
        _patch_first_conv_for_grayscale(model, "features.0")
    return model


def build_efficientnet_v2_s(num_classes: int) -> nn.Module:
    model = tvm.efficientnet_v2_s(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def build_convnext_large(num_classes: int) -> nn.Module:
    model = tvm.convnext_large(weights=None)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def build_resnet50(num_classes: int, grayscale: bool = False) -> nn.Module:
    model = tvm.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if grayscale:
        _patch_first_conv_for_grayscale(model, "conv1")
    return model


def build_densenet121(num_classes: int, grayscale: bool = False) -> nn.Module:
    model = tvm.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    if grayscale:
        _patch_first_conv_for_grayscale(model, "features.conv0")
    return model


MODEL_REGISTRY = {
    "vgg16": build_vgg16,
    "efficientnet_v2_s": build_efficientnet_v2_s,
    "convnext_large": build_convnext_large,
    "resnet50": build_resnet50,
    "densenet121": build_densenet121,
}


def get_model(name: str, num_classes: int, grayscale: bool = False) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    builder = MODEL_REGISTRY[name]
    if name in ("vgg16", "resnet50", "densenet121"):
        return builder(num_classes, grayscale=grayscale)
    return builder(num_classes)


if __name__ == "__main__":
    # Quick sanity check: build every model and run one forward pass.
    for name in MODEL_REGISTRY:
        gray = name in ("vgg16", "resnet50", "densenet121")
        m = get_model(name, num_classes=10, grayscale=False)
        x = torch.randn(2, 3, 224, 224) if name != "vgg16" else torch.randn(2, 3, 224, 224)
        y = m(x)
        print(f"{name}: output shape {tuple(y.shape)}")
