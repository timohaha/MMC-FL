"""ImageNet 数据集使用的 ResNet-50/101/152 实现。"""

import torch
import torch.nn as nn

__all__ = ['ResNet', 'resnet18', 'resnet50', 'resnet101', 'resnet152']


def conv7x7(in_planes: int, places: int, stride: int = 2):
    """网络首层：7x7 卷积 + BN + ReLU + MaxPool。"""
    return nn.Sequential(
        nn.Conv2d(in_planes, places, kernel_size=7, stride=stride, padding=3, bias=False),
        nn.BatchNorm2d(places),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    )


class Bottleneck(nn.Module):
    """瓶颈残差块，默认通道扩展倍率为 4。"""

    def __init__(self, in_places: int, places: int, stride: int = 1,
                 downsampling: bool = False, expansion: int = 4):
        super().__init__()
        self.expansion = expansion
        self.downsampling = downsampling

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_places, places, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(places),
            nn.ReLU(inplace=True),
            nn.Conv2d(places, places, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(places),
            nn.ReLU(inplace=True),
            nn.Conv2d(places, places * self.expansion, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(places * self.expansion),
        )

        if downsampling:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_places, places * self.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(places * self.expansion),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.bottleneck(x)
        if self.downsampling:
            residual = self.downsample(x)
        return self.relu(out + residual)


class ResNet(nn.Module):
    """ImageNet 风格 ResNet，forward 返回 (特征, 分类 logits)。"""

    def __init__(self, blocks, num_classes: int = 1000, expansion: int = 4):
        super().__init__()
        self.expansion = expansion
        self.conv1 = conv7x7(3, 64)
        self.layer1 = self.make_layer(64, 64, blocks[0], stride=1)
        self.layer2 = self.make_layer(256, 128, blocks[1], stride=2)
        self.layer3 = self.make_layer(512, 256, blocks[2], stride=2)
        self.layer4 = self.make_layer(1024, 512, blocks[3], stride=2)

        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc = nn.Linear(2048, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def make_layer(self, in_places: int, places: int, block: int, stride: int):
        """构造一个 ResNet 阶段。"""
        layers = [Bottleneck(in_places, places, stride, downsampling=True)]
        for _ in range(1, block):
            layers.append(Bottleneck(places * self.expansion, places))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        feature = x.view(x.size(0), -1)
        return feature, self.fc(feature)


def resnet18() -> ResNet:
    return ResNet([2, 2, 2, 2])


def resnet50() -> ResNet:
    return ResNet([3, 4, 6, 3])


def resnet101() -> ResNet:
    return ResNet([3, 4, 23, 3])


def resnet152() -> ResNet:
    return ResNet([3, 8, 36, 3])


if __name__ == '__main__':
    model = resnet50()
    print(model)
    inputs = torch.randn(1, 3, 224, 224)
    feature, out = model(inputs)
    print(feature.shape, out.shape)
