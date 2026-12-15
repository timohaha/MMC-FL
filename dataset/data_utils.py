"""数据集划分统计与 PyTorch Dataset 包装工具。"""

from typing import List, Sequence

import numpy as np
from torch.utils.data.dataset import Dataset


def classify_label(dataset, num_classes: int) -> List[List[int]]:
    """按类别对数据集索引分组。

    Args:
        dataset: 可迭代的 (样本, 标签) 数据集。
        num_classes: 类别总数。

    Returns:
        长度为 num_classes 的列表，每个元素为对应类别的样本索引列表。
    """
    label_to_indices = [[] for _ in range(num_classes)]
    for index, datum in enumerate(dataset):
        label_to_indices[datum[1]].append(index)
    return label_to_indices


def show_clients_data_distribution(dataset, clients_indices: Sequence[Sequence[int]],
                                   num_classes: int) -> List[List[int]]:
    """统计并打印每个客户端的各类别样本数量。

    Returns:
        列表 client_class_counts[i][c] 表示客户端 i 中类别 c 的样本数。
    """
    client_class_counts = []
    for client, indices in enumerate(clients_indices):
        class_counts = [0 for _ in range(num_classes)]
        for index in indices:
            label = dataset[index][1]
            class_counts[label] += 1
        client_class_counts.append(class_counts)
        print(f'{client}: {class_counts}')
    return client_class_counts


def partition_train_teacher(list_label2indices: List[List[int]], ipc: int,
                            seed: int = 0) -> List[List[int]]:
    """从每个类别中抽取 ipc 个样本作为教师数据。"""
    random_state = np.random.RandomState(seed)
    teacher_indices = []
    for indices in list_label2indices:
        shuffled = list(indices)
        random_state.shuffle(shuffled)
        teacher_indices.append(shuffled[:ipc])
    return teacher_indices


def partition_unlabel(list_label2indices: List[List[int]], num_data_train: int,
                      seed: int = 0) -> List[List[int]]:
    """从每个类别中抽取无标签训练样本。"""
    random_state = np.random.RandomState(seed)
    unlabel_indices = []
    for indices in list_label2indices:
        shuffled = list(indices)
        random_state.shuffle(shuffled)
        unlabel_indices.append(shuffled[:num_data_train // 100])
    return unlabel_indices


def label_indices2indices(list_label2indices: Sequence[Sequence[int]]) -> List[int]:
    """按类别分组的索引列表展平为一维索引列表。"""
    indices = []
    for class_indices in list_label2indices:
        indices.extend(class_indices)
    return indices


class Indices2Dataset(Dataset):
    """按给定索引子集访问底层数据集的包装器。"""

    def __init__(self, dataset):
        self.dataset = dataset
        self.indices = None

    def load(self, indices: Sequence[int]) -> None:
        """载入当前客户端可用的样本索引。"""
        self.indices = indices

    def __getitem__(self, index):
        if self.indices is None:
            raise RuntimeError('请先调用 load() 设置样本索引')
        sample_index = self.indices[index]
        return self.dataset[sample_index]

    def __len__(self) -> int:
        if self.indices is None:
            return 0
        return len(self.indices)


class TensorDataset(Dataset):
    """由特征张量与标签张量构成的数据集。"""

    def __init__(self, images, labels):
        self.images = images.detach().float()
        self.labels = labels.detach()

    def __getitem__(self, index):
        return self.images[index], self.labels[index]

    def __len__(self) -> int:
        return self.images.shape[0]


def get_class_num(class_list: Sequence[int]):
    """从每类样本数向量中返回非零类别的索引与样本数。"""
    class_indices, class_counts = [], []
    for class_index, count in enumerate(class_list):
        if count != 0:
            class_indices.append(class_index)
            class_counts.append(count)
    return class_indices, class_counts
