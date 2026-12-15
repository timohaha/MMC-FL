"""图像增强算子与 AutoAugment 策略。"""

from .auto_augment import CIFAR10Policy, Cutout, ImageNetPolicy, SVHNPolicy, SubPolicy
from .operations import (AutoContrast, Brightness, Color, Contrast, Equalize,
                         Invert, Posterize, Rotate, Sharpness, ShearX, ShearY,
                         Solarize, TranslateX, TranslateY)

__all__ = [
    'ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate', 'Color',
    'Posterize', 'Solarize', 'Contrast', 'Sharpness', 'Brightness',
    'AutoContrast', 'Equalize', 'Invert', 'SubPolicy', 'Cutout',
    'ImageNetPolicy', 'CIFAR10Policy', 'SVHNPolicy',
]
