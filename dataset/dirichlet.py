"""基于 Dirichlet 分布的非独立同分布（Non-IID）数据划分。"""

import functools
import math
from typing import List, Sequence, Tuple

import numpy as np


def clients_indices(list_label2indices: Sequence[Sequence[int]], num_classes: int,
                    num_clients: int, non_iid_alpha: float, seed=None) -> List[List[int]]:
    """按 Dirichlet 分布将各 clients 的样本索引划分好。

    Args:
        list_label2indices: 按类别分组的样本索引。
        num_classes: 类别数。
        num_clients: 客户端数。
        non_iid_alpha: Dirichlet 参数，越小异质性越强。
        seed: 随机种子。

    Returns:
        每个客户端对应的样本索引列表。
    """
    indices2targets: List[Tuple[int, int]] = []
    for label, indices in enumerate(list_label2indices):
        for index in indices:
            indices2targets.append((index, label))

    batch_indices = build_non_iid_by_dirichlet(
        seed=seed,
        indices2targets=indices2targets,
        non_iid_alpha=non_iid_alpha,
        num_classes=num_classes,
        num_indices=len(indices2targets),
        n_workers=num_clients,
    )
    indices_dirichlet = functools.reduce(lambda x, y: x + y, batch_indices)
    return partition_balance(indices_dirichlet, num_clients)


def partition_balance(indices: Sequence[int], num_split: int) -> List[List[int]]:
    """将索引近乎均等地切分为 num_split 份。"""
    num_per_part, remainder = len(indices) // num_split, len(indices) % num_split
    parts: List[List[int]] = []
    start, remainder_used = 0, 0
    while start < len(indices):
        if remainder_used < remainder:
            parts.append(indices[start:start + num_per_part + 1])
            start += num_per_part + 1
            remainder_used += 1
        else:
            parts.append(indices[start:start + num_per_part])
            start += num_per_part
    return parts


def build_non_iid_by_dirichlet(seed, indices2targets, non_iid_alpha,
                               num_classes, num_indices, n_workers) -> List[List[int]]:
    """使用 Dirichlet 分布逐类别地将数据分配给各客户端。

    参考实现：https://github.com/TsinghuaC3I/Federal-Learning-Benchmark
    """
    random_state = np.random.RandomState(seed)
    n_auxiliary_workers = 10
    assert n_auxiliary_workers <= n_workers

    random_state.shuffle(indices2targets)

    from_index = 0
    splitted_targets = []
    num_splits = math.ceil(n_workers / n_auxiliary_workers)
    split_n_workers = [
        n_auxiliary_workers
        if idx < num_splits - 1
        else n_workers - n_auxiliary_workers * (num_splits - 1)
        for idx in range(num_splits)
    ]

    for idx in range(num_splits):
        to_index = from_index + int(n_auxiliary_workers / n_workers * num_indices)
        splitted_targets.append(
            indices2targets[
                from_index: (num_indices if idx == num_splits - 1 else to_index)
            ]
        )
        from_index = to_index

    idx_batch: List[List[int]] = []
    for targets in splitted_targets:
        targets = np.array(targets)
        targets_size = len(targets)
        current_workers = min(n_auxiliary_workers, n_workers)
        n_workers -= n_auxiliary_workers

        min_size = 0
        current_idx_batch = None
        while min_size < int(0.50 * targets_size / current_workers):
            current_idx_batch = [[] for _ in range(current_workers)]
            for class_index in range(num_classes):
                class_positions = np.where(targets[:, 1] == class_index)[0]
                class_indices = targets[class_positions, 0]

                try:
                    proportions = random_state.dirichlet(
                        np.repeat(non_iid_alpha, current_workers)
                    )
                    proportions = np.array([
                        prob * (len(client_idx) < targets_size / current_workers)
                        for prob, client_idx in zip(proportions, current_idx_batch)
                    ])
                    proportions = proportions / proportions.sum()
                    proportions = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
                    current_idx_batch = [
                        client_idx + indices.tolist()
                        for client_idx, indices in zip(
                            current_idx_batch, np.split(class_indices, proportions)
                        )
                    ]
                    sizes = [len(client_idx) for client_idx in current_idx_batch]
                    min_size = min(sizes)
                except ZeroDivisionError:
                    pass

        if current_idx_batch is not None:
            idx_batch += current_idx_batch

    return idx_batch
