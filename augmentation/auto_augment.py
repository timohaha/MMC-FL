"""AutoAugment 子策略集合（ImageNet / CIFAR-10 / SVHN）。"""

import random

import numpy as np
import torch

from .operations import (AutoContrast, Brightness, Color, Contrast, Equalize,
                         Invert, Posterize, Rotate, Sharpness, ShearX, ShearY,
                         Solarize, TranslateX, TranslateY)

FILLCOLOR = (128, 128, 128)


class ImageNetPolicy:
    """随机选用 ImageNet 上搜索得到的 24 个子策略之一。"""

    def __init__(self, fillcolor=FILLCOLOR):
        self.policies = [
            SubPolicy(0.4, 'posterize', 8, 0.6, 'rotate', 9, fillcolor),
            SubPolicy(0.6, 'solarize', 5, 0.6, 'autocontrast', 5, fillcolor),
            SubPolicy(0.8, 'equalize', 8, 0.6, 'equalize', 3, fillcolor),
            SubPolicy(0.6, 'posterize', 7, 0.6, 'posterize', 6, fillcolor),
            SubPolicy(0.4, 'equalize', 7, 0.2, 'solarize', 4, fillcolor),

            SubPolicy(0.4, 'equalize', 4, 0.8, 'rotate', 8, fillcolor),
            SubPolicy(0.6, 'solarize', 3, 0.6, 'equalize', 7, fillcolor),
            SubPolicy(0.8, 'posterize', 5, 1.0, 'equalize', 2, fillcolor),
            SubPolicy(0.2, 'rotate', 3, 0.6, 'solarize', 8, fillcolor),
            SubPolicy(0.6, 'equalize', 8, 0.4, 'posterize', 6, fillcolor),

            SubPolicy(0.8, 'rotate', 8, 0.4, 'color', 0, fillcolor),
            SubPolicy(0.4, 'rotate', 9, 0.6, 'equalize', 2, fillcolor),
            SubPolicy(0.0, 'equalize', 7, 0.8, 'equalize', 8, fillcolor),
            SubPolicy(0.6, 'invert', 4, 1.0, 'equalize', 8, fillcolor),
            SubPolicy(0.6, 'color', 4, 1.0, 'contrast', 8, fillcolor),

            SubPolicy(0.8, 'rotate', 8, 1.0, 'color', 2, fillcolor),
            SubPolicy(0.8, 'color', 8, 0.8, 'solarize', 7, fillcolor),
            SubPolicy(0.4, 'sharpness', 7, 0.6, 'invert', 8, fillcolor),
            SubPolicy(0.6, 'shearX', 5, 1.0, 'equalize', 9, fillcolor),
            SubPolicy(0.4, 'color', 0, 0.6, 'equalize', 3, fillcolor),

            SubPolicy(0.4, 'equalize', 7, 0.2, 'solarize', 4, fillcolor),
            SubPolicy(0.6, 'solarize', 5, 0.6, 'autocontrast', 5, fillcolor),
            SubPolicy(0.6, 'invert', 4, 1.0, 'equalize', 8, fillcolor),
            SubPolicy(0.6, 'color', 4, 1.0, 'contrast', 8, fillcolor),
            SubPolicy(0.8, 'equalize', 8, 0.6, 'equalize', 3, fillcolor),
        ]

    def __call__(self, img):
        return self.policies[random.randint(0, len(self.policies) - 1)](img)

    def __repr__(self):
        return 'AutoAugment ImageNet Policy'


class CIFAR10Policy:
    """随机选用 CIFAR-10 上搜索得到的 25 个子策略之一。"""

    def __init__(self, fillcolor=FILLCOLOR):
        self.policies = [
            SubPolicy(0.1, 'invert', 7, 0.2, 'contrast', 6, fillcolor),
            SubPolicy(0.7, 'rotate', 2, 0.3, 'translateX', 9, fillcolor),
            SubPolicy(0.8, 'sharpness', 1, 0.9, 'sharpness', 3, fillcolor),
            SubPolicy(0.5, 'shearY', 8, 0.7, 'translateY', 9, fillcolor),
            SubPolicy(0.5, 'autocontrast', 8, 0.9, 'equalize', 2, fillcolor),

            SubPolicy(0.2, 'shearY', 7, 0.3, 'posterize', 7, fillcolor),
            SubPolicy(0.4, 'color', 3, 0.6, 'brightness', 7, fillcolor),
            SubPolicy(0.3, 'sharpness', 9, 0.7, 'brightness', 9, fillcolor),
            SubPolicy(0.6, 'equalize', 5, 0.5, 'equalize', 1, fillcolor),
            SubPolicy(0.6, 'contrast', 7, 0.6, 'sharpness', 5, fillcolor),

            SubPolicy(0.7, 'color', 7, 0.5, 'translateX', 8, fillcolor),
            SubPolicy(0.3, 'equalize', 7, 0.4, 'autocontrast', 8, fillcolor),
            SubPolicy(0.4, 'translateY', 3, 0.2, 'sharpness', 6, fillcolor),
            SubPolicy(0.9, 'brightness', 6, 0.2, 'color', 8, fillcolor),
            SubPolicy(0.5, 'solarize', 2, 0.0, 'invert', 3, fillcolor),

            SubPolicy(0.2, 'equalize', 0, 0.6, 'autocontrast', 0, fillcolor),
            SubPolicy(0.2, 'equalize', 8, 0.6, 'equalize', 4, fillcolor),
            SubPolicy(0.9, 'color', 9, 0.6, 'equalize', 6, fillcolor),
            SubPolicy(0.8, 'autocontrast', 4, 0.2, 'solarize', 8, fillcolor),
            SubPolicy(0.1, 'brightness', 3, 0.7, 'color', 0, fillcolor),

            SubPolicy(0.4, 'solarize', 5, 0.9, 'autocontrast', 3, fillcolor),
            SubPolicy(0.9, 'translateY', 9, 0.7, 'translateY', 9, fillcolor),
            SubPolicy(0.9, 'autocontrast', 2, 0.8, 'solarize', 3, fillcolor),
            SubPolicy(0.8, 'equalize', 8, 0.1, 'invert', 3, fillcolor),
            SubPolicy(0.7, 'translateY', 9, 0.9, 'autocontrast', 1, fillcolor),
        ]

    def __call__(self, img):
        return self.policies[random.randint(0, len(self.policies) - 1)](img)

    def __repr__(self):
        return 'AutoAugment CIFAR10 Policy'


class SVHNPolicy:
    """随机选用 SVHN 上搜索得到的 25 个子策略之一。"""

    def __init__(self, fillcolor=FILLCOLOR):
        self.policies = [
            SubPolicy(0.9, 'shearX', 4, 0.2, 'invert', 3, fillcolor),
            SubPolicy(0.9, 'shearY', 8, 0.7, 'invert', 5, fillcolor),
            SubPolicy(0.6, 'equalize', 5, 0.6, 'solarize', 6, fillcolor),
            SubPolicy(0.9, 'invert', 3, 0.6, 'equalize', 3, fillcolor),
            SubPolicy(0.6, 'equalize', 1, 0.9, 'rotate', 3, fillcolor),

            SubPolicy(0.9, 'shearX', 4, 0.8, 'autocontrast', 3, fillcolor),
            SubPolicy(0.9, 'shearY', 8, 0.4, 'invert', 5, fillcolor),
            SubPolicy(0.9, 'shearY', 5, 0.2, 'solarize', 6, fillcolor),
            SubPolicy(0.9, 'invert', 6, 0.8, 'autocontrast', 1, fillcolor),
            SubPolicy(0.6, 'equalize', 3, 0.9, 'rotate', 3, fillcolor),

            SubPolicy(0.9, 'shearX', 4, 0.3, 'solarize', 3, fillcolor),
            SubPolicy(0.8, 'shearY', 8, 0.7, 'invert', 4, fillcolor),
            SubPolicy(0.9, 'equalize', 5, 0.6, 'translateY', 6, fillcolor),
            SubPolicy(0.9, 'invert', 4, 0.6, 'equalize', 7, fillcolor),
            SubPolicy(0.3, 'contrast', 3, 0.8, 'rotate', 4, fillcolor),

            SubPolicy(0.8, 'invert', 5, 0.0, 'translateY', 2, fillcolor),
            SubPolicy(0.7, 'shearY', 6, 0.4, 'solarize', 8, fillcolor),
            SubPolicy(0.6, 'invert', 4, 0.8, 'rotate', 4, fillcolor),
            SubPolicy(0.3, 'shearY', 7, 0.9, 'translateX', 3, fillcolor),
            SubPolicy(0.1, 'shearX', 6, 0.6, 'invert', 5, fillcolor),

            SubPolicy(0.7, 'solarize', 2, 0.6, 'translateY', 7, fillcolor),
            SubPolicy(0.8, 'shearY', 4, 0.8, 'invert', 8, fillcolor),
            SubPolicy(0.7, 'shearX', 9, 0.8, 'translateY', 3, fillcolor),
            SubPolicy(0.8, 'shearY', 5, 0.7, 'autocontrast', 3, fillcolor),
            SubPolicy(0.7, 'shearX', 2, 0.1, 'invert', 5, fillcolor),
        ]

    def __call__(self, img):
        return self.policies[random.randint(0, len(self.policies) - 1)](img)

    def __repr__(self):
        return 'AutoAugment SVHN Policy'


class SubPolicy:
    """由两个图像操作组成的自动增强子策略。"""

    def __init__(self, p1, operation1, magnitude_idx1, p2, operation2,
                 magnitude_idx2, fillcolor=FILLCOLOR):
        ranges = {
            'shearX': np.linspace(0, 0.3, 10),
            'shearY': np.linspace(0, 0.3, 10),
            'translateX': np.linspace(0, 150 / 331, 10),
            'translateY': np.linspace(0, 150 / 331, 10),
            'rotate': np.linspace(0, 30, 10),
            'color': np.linspace(0.0, 0.9, 10),
            'posterize': np.round(np.linspace(8, 4, 10), 0).astype(int),
            'solarize': np.linspace(256, 0, 10),
            'contrast': np.linspace(0.0, 0.9, 10),
            'sharpness': np.linspace(0.0, 0.9, 10),
            'brightness': np.linspace(0.0, 0.9, 10),
            'autocontrast': [0] * 10,
            'equalize': [0] * 10,
            'invert': [0] * 10,
        }
        operations = {
            'shearX': ShearX(fillcolor=fillcolor),
            'shearY': ShearY(fillcolor=fillcolor),
            'translateX': TranslateX(fillcolor=fillcolor),
            'translateY': TranslateY(fillcolor=fillcolor),
            'rotate': Rotate(),
            'color': Color(),
            'posterize': Posterize(),
            'solarize': Solarize(),
            'contrast': Contrast(),
            'sharpness': Sharpness(),
            'brightness': Brightness(),
            'autocontrast': AutoContrast(),
            'equalize': Equalize(),
            'invert': Invert(),
        }

        self.p1 = p1
        self.operation1 = operations[operation1]
        self.magnitude1 = ranges[operation1][magnitude_idx1]
        self.p2 = p2
        self.operation2 = operations[operation2]
        self.magnitude2 = ranges[operation2][magnitude_idx2]

    def __call__(self, img):
        if random.random() < self.p1:
            img = self.operation1(img, self.magnitude1)
        if random.random() < self.p2:
            img = self.operation2(img, self.magnitude2)
        return img


class Cutout:
    """随机遮挡图像中的一块或多块正方形区域。

    Args:
        n_holes: 每幅图像的遮挡块数。
        length: 每个遮挡块的边长（像素）。
    """

    def __init__(self, n_holes: int, length: int):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """img: 形状为 [C, H, W] 的张量。"""
        height, width = img.size(1), img.size(2)
        mask = np.ones((height, width), np.float32)

        for _ in range(self.n_holes):
            y = np.random.randint(height)
            x = np.random.randint(width)
            y1, y2 = np.clip(y - self.length // 2, 0, height), np.clip(y + self.length // 2, 0, height)
            x1, x2 = np.clip(x - self.length // 2, 0, width), np.clip(x + self.length // 2, 0, width)
            mask[y1:y2, x1:x2] = 0.0

        mask = torch.from_numpy(mask).expand_as(img)
        return img * mask
