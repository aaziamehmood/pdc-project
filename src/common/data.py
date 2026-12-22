"""
Dataset loaders for CIFAR-10 (DDP/FSDP experiment) and MNIST (Parameter Server
experiment). Both datasets are downloaded automatically by torchvision on
first run and are fully public (CIFAR-10: Krizhevsky 2009, MNIST: LeCun et al.)

Usage:
    from src.common.data import get_cifar10_loaders, get_mnist_loaders
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    image_size: int = 224,
    distributed: bool = False,
    world_size: int = 1,
    rank: int = 0,
    num_workers: int = 4,
):
    """CIFAR-10 resized to `image_size` so it is compatible with ImageNet-style
    backbones (VGG16 / EfficientNet_V2 / ConvNeXt_Large), exactly as the
    reference paper requires standard torchvision classifiers."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)

    train_sampler = None
    if distributed:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader, train_sampler


def get_mnist_loaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    image_size: int = 224,
    num_workers: int = 2,
    worker_id: int | None = None,
    num_workers_total: int | None = None,
):
    """MNIST, resized to `image_size` to match ImageNet-style backbones used
    in the Parameter Server experiment (ResNet50 / DenseNet121 / VGG16).

    If worker_id/num_workers_total are given, the training set is sharded
    (non-overlapping contiguous shards) across PS workers, matching standard
    data-parallel Parameter Server semantics.
    """
    tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )
    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=tf)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=tf)

    if worker_id is not None and num_workers_total is not None:
        n = len(train_set)
        shard = n // num_workers_total
        start = worker_id * shard
        end = n if worker_id == num_workers_total - 1 else start + shard
        train_set = torch.utils.data.Subset(train_set, list(range(start, end)))

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader
