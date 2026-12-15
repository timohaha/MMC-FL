"""AutoAugment 使用的基础图像变换算子。"""

import random

from PIL import Image, ImageEnhance, ImageOps

# 兼容不同版本的 Pillow（新版将常量移入 Image.Transform / Image.Resampling）
AFFINE = getattr(Image, 'AFFINE', Image.Transform.AFFINE)
BICUBIC = getattr(Image, 'BICUBIC', Image.Resampling.BICUBIC)

FILLCOLOR = (128, 128, 128)


class ShearX:
    """水平剪切变换。"""

    def __init__(self, fillcolor=FILLCOLOR):
        self.fillcolor = fillcolor

    def __call__(self, x, magnitude):
        return x.transform(
            x.size, AFFINE,
            (1, magnitude * random.choice([-1, 1]), 0, 0, 1, 0),
            BICUBIC, fillcolor=self.fillcolor,
        )


class ShearY:
    """垂直剪切变换。"""

    def __init__(self, fillcolor=FILLCOLOR):
        self.fillcolor = fillcolor

    def __call__(self, x, magnitude):
        return x.transform(
            x.size, AFFINE,
            (1, 0, 0, magnitude * random.choice([-1, 1]), 1, 0),
            BICUBIC, fillcolor=self.fillcolor,
        )


class TranslateX:
    """水平平移变换。"""

    def __init__(self, fillcolor=FILLCOLOR):
        self.fillcolor = fillcolor

    def __call__(self, x, magnitude):
        return x.transform(
            x.size, AFFINE,
            (1, 0, magnitude * x.size[0] * random.choice([-1, 1]), 0, 1, 0),
            fillcolor=self.fillcolor,
        )


class TranslateY:
    """垂直平移变换。"""

    def __init__(self, fillcolor=FILLCOLOR):
        self.fillcolor = fillcolor

    def __call__(self, x, magnitude):
        return x.transform(
            x.size, AFFINE,
            (1, 0, 0, 0, 1, magnitude * x.size[1] * random.choice([-1, 1])),
            fillcolor=self.fillcolor,
        )


class Rotate:
    """随机角度旋转，填充色为灰色。"""

    def __call__(self, x, magnitude):
        rotated = x.convert('RGBA').rotate(magnitude * random.choice([-1, 1]))
        return Image.composite(rotated, Image.new('RGBA', rotated.size, (128,) * 4),
                               rotated).convert(x.mode)


class Color:
    """色彩饱和度调整。"""

    def __call__(self, x, magnitude):
        return ImageEnhance.Color(x).enhance(1 + magnitude * random.choice([-1, 1]))


class Posterize:
    """色彩量化（降低每个通道的位数）。"""

    def __call__(self, x, magnitude):
        return ImageOps.posterize(x, magnitude)


class Solarize:
    """反转高于阈值的像素。"""

    def __call__(self, x, magnitude):
        return ImageOps.solarize(x, magnitude)


class Contrast:
    """对比度调整。"""

    def __call__(self, x, magnitude):
        return ImageEnhance.Contrast(x).enhance(1 + magnitude * random.choice([-1, 1]))


class Sharpness:
    """锐度调整。"""

    def __call__(self, x, magnitude):
        return ImageEnhance.Sharpness(x).enhance(1 + magnitude * random.choice([-1, 1]))


class Brightness:
    """亮度调整。"""

    def __call__(self, x, magnitude):
        return ImageEnhance.Brightness(x).enhance(1 + magnitude * random.choice([-1, 1]))


class AutoContrast:
    """自动对比度拉伸。"""

    def __call__(self, x, magnitude):
        return ImageOps.autocontrast(x)


class Equalize:
    """直方图均衡化。"""

    def __call__(self, x, magnitude):
        return ImageOps.equalize(x)


class Invert:
    """颜色反转。"""

    def __call__(self, x, magnitude):
        return ImageOps.invert(x)
