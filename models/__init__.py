"""神经网络模型定义。"""

from .resnet_cifar import ResNetCifar
from .resnet_imagenet import ResNet

__all__ = ['ResNetCifar', 'ResNet']
