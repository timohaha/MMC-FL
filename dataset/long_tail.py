"""长尾（类别不平衡）数据分布构造。"""

import copy
from typing import List, Sequence

import numpy as np

from .data_utils import label_indices2indices


def get_img_num_per_cls(list_label2indices_train: Sequence[Sequence[int]], num_classes: int,
                        imb_factor: float, imb_type: str) -> List[int]:
    """按指数衰减计算每个类别保留的样本数量。"""
    img_max = len(list_label2indices_train) / num_classes
    img_num_per_cls: List[int] = []
    if imb_type == 'exp':
        for class_index in range(num_classes):
            count = int(img_max * (imb_factor ** (class_index / (num_classes - 1.0))))
            img_num_per_cls.append(count)
    return img_num_per_cls


def train_long_tail(list_label2indices_train: List[List[int]], num_classes: int,
                    imb_factor: float, imb_type: str):
    """将训练集裁剪为指定的长尾分布。

    Returns:
        (每类保留样本数, 裁剪后的按类别分组索引)
    """
    all_indices = label_indices2indices(copy.deepcopy(list_label2indices_train))
    img_num_list = get_img_num_per_cls(all_indices, num_classes, imb_factor, imb_type)
    print('img_num_class')
    print(img_num_list)

    class_indices_list: List[List[int]] = []
    for class_index, img_num in zip(range(num_classes), img_num_list):
        indices = list_label2indices_train[class_index]
        np.random.shuffle(indices)
        class_indices_list.append(indices[:img_num])

    total_indices = label_indices2indices(class_indices_list)
    print('All num_data_train')
    print(len(total_indices))
    return img_num_list, class_indices_list
