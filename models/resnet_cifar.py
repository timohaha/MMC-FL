"""面向 CIFAR 数据集的小型 ResNet 实现。"""

import math

import torch.nn as nn


def norm2d(group_norm_num_groups, planes: int):
    """根据配置返回 GroupNorm 或 BatchNorm2d。"""
    if group_norm_num_groups is not None and group_norm_num_groups > 0:
        # group_norm_num_groups == planes 时为 InstanceNorm，== 1 时为 LayerNorm
        return nn.GroupNorm(group_norm_num_groups, planes)
    return nn.BatchNorm2d(planes)


def conv3x3(in_planes: int, out_planes: int, stride: int = 1):
    """带 padding 的 3x3 卷积。"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3,
                     stride=stride, padding=1, bias=False)


class ResNetBase(nn.Module):
    """ResNet 通用基类，提供权重初始化与残差块构造。"""

    def _decide_num_classes(self):
        if self.dataset in ('cifar10', 'svhn'):
            return 10
        if self.dataset == 'cifar100':
            return 100
        if 'imagenet' in self.dataset:
            return 1000
        if self.dataset == 'femnist':
            return 62
        return None

    def _weight_initialization(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                n = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                module.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()

    def _make_block(self, block_fn, planes: int, block_num: int, stride: int = 1,
                    group_norm_num_groups=None):
        """构造由 block_num 个残差块组成的网络层。"""
        downsample = None
        if stride != 1 or self.inplanes != planes * block_fn.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block_fn.expansion,
                          kernel_size=1, stride=stride, bias=False),
                norm2d(group_norm_num_groups, planes * block_fn.expansion),
            )

        layers = [
            block_fn(self.inplanes, planes, stride, downsample, group_norm_num_groups)
        ]
        self.inplanes = planes * block_fn.expansion
        for _ in range(1, block_num):
            layers.append(block_fn(self.inplanes, planes,
                                   group_norm_num_groups=group_norm_num_groups))
        return nn.Sequential(*layers)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
                    if self.freeze_bn_affine:
                        module.weight.requires_grad = False
                        module.bias.requires_grad = False


class Bottleneck(nn.Module):
    """瓶颈残差块：[1x1, x] -> [3x3, x] -> [1x1, 4x]。"""

    expansion = 4

    def __init__(self, in_planes: int, out_planes: int, stride: int = 1,
                 downsample=None, group_norm_num_groups=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False)
        self.bn1 = norm2d(group_norm_num_groups, out_planes)

        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = norm2d(group_norm_num_groups, out_planes)

        self.conv3 = nn.Conv2d(out_planes, out_planes * 4, kernel_size=1, bias=False)
        self.bn3 = norm2d(group_norm_num_groups, out_planes * 4)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class BasicBlock(nn.Module):
    """基础残差块：[3x3, x] -> [3x3, x]。"""

    expansion = 1

    def __init__(self, in_planes: int, out_planes: int, stride: int = 1,
                 downsample=None, group_norm_num_groups=None):
        super().__init__()
        self.conv1 = conv3x3(in_planes, out_planes, stride)
        self.bn1 = norm2d(group_norm_num_groups, out_planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(out_planes, out_planes)
        self.bn2 = norm2d(group_norm_num_groups, out_planes)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class ResNetCifar(ResNetBase):
    """CIFAR 数据集使用的 ResNet，forward 返回 (特征, 分类 logits)。"""

    def __init__(self, resnet_size: int = 8, scaling: int = 4,
                 save_activations: bool = False, group_norm_num_groups=None,
                 freeze_bn: bool = False, freeze_bn_affine: bool = False,
                 num_classes: int = 10):
        super().__init__()
        self.freeze_bn = freeze_bn
        self.freeze_bn_affine = freeze_bn_affine

        if resnet_size % 6 != 2:
            raise ValueError(f'resnet_size 必须满足 6n+2，当前为 {resnet_size}')
        block_nums = (resnet_size - 2) // 6
        block_fn = Bottleneck if resnet_size >= 44 else BasicBlock

        self.num_classes = num_classes
        assert int(16 * scaling) > 0
        self.inplanes = int(16 * scaling)

        self.conv1 = nn.Conv2d(3, 16 * scaling, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = norm2d(group_norm_num_groups, int(16 * scaling))
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_block(block_fn, int(16 * scaling), block_nums,
                                       group_norm_num_groups=group_norm_num_groups)
        self.layer2 = self._make_block(block_fn, int(32 * scaling), block_nums,
                                       stride=2, group_norm_num_groups=group_norm_num_groups)
        self.layer3 = self._make_block(block_fn, int(64 * scaling), block_nums,
                                       stride=2, group_norm_num_groups=group_norm_num_groups)

        self.avgpool = nn.AvgPool2d(kernel_size=8)
        self.classifier = nn.Linear(int(64 * scaling * block_fn.expansion), num_classes)

        self._weight_initialization()

        self.save_activations = save_activations
        self.activations = None

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))

        x = self.layer1(x)
        activation1 = x
        x = self.layer2(x)
        activation2 = x
        x = self.layer3(x)
        activation3 = x

        x = self.avgpool(x)
        feature = x.view(x.size(0), -1)
        logits = self.classifier(feature)

        if self.save_activations:
            self.activations = [activation1, activation2, activation3]

        return feature, logits


if __name__ == '__main__':
    model = ResNetCifar(num_classes=10)
    print(model)
