"""ImageNet-LT 数据集加载器。"""

import os
from typing import List

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class LT_Dataset(Dataset):
    """由标注文本文件定义的长尾图像数据集。"""

    def __init__(self, root: str, txt: str, transform=None):
        self.image_paths: List[str] = []
        self.labels: List[int] = []
        self.transform = transform
        with open(txt) as file:
            for line in file:
                parts = line.split()
                self.image_paths.append(os.path.join(root, parts[0]))
                self.labels.append(int(parts[1]))
        # 采样器需要使用 targets 属性
        self.targets = self.labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        path = self.image_paths[index]
        label = self.labels[index]
        with open(path, 'rb') as file:
            sample = Image.open(file).convert('RGB')
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, label


class ImageNetLTDataLoader(DataLoader):
    """ImageNet-LT 数据加载器，同时暴露类别索引与每类样本数。"""

    def __init__(self, shuffle: bool = True, training: bool = True):
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ImageNet_LT')
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        if training:
            dataset = LT_Dataset(data_dir,
                                 os.path.join(data_dir, 'ImageNet_LT_train.txt'),
                                 train_transform)
            val_dataset = LT_Dataset(data_dir,
                                     os.path.join(data_dir, 'ImageNet_LT_val.txt'),
                                     train_transform)
        else:
            dataset = LT_Dataset(data_dir,
                                 os.path.join(data_dir, 'ImageNet_LT_test.txt'),
                                 test_transform)
            val_dataset = None

        self.dataset = dataset
        self.val_dataset = val_dataset
        self.n_samples = len(dataset)
        num_classes = len(np.unique(dataset.targets))
        assert num_classes == 1000
        self.num_classes = num_classes
        self.list_label2indices = self.classify_index_label()

        cls_num_list = [0] * num_classes
        for label in dataset.targets:
            cls_num_list[label] += 1
        self.cls_num_list = cls_num_list
        self.shuffle = shuffle

        super().__init__(dataset=self.dataset, shuffle=self.shuffle)

    def split_validation(self):
        """返回验证集加载器；若当前为测试模式则返回 None。"""
        if self.val_dataset is None:
            return None
        return DataLoader(dataset=self.val_dataset, shuffle=True)

    def classify_index_label(self) -> List[List[int]]:
        """按类别对数据集索引分组。"""
        label_to_indices = [[] for _ in range(self.num_classes)]
        for index, (_, label) in enumerate(self.dataset):
            label_to_indices[label].append(index)
        return label_to_indices
