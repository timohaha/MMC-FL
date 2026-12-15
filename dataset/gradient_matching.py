"""梯度匹配损失函数，用于联邦特征优化。"""

import torch


def match_loss(gw_syn, gw_real, args) -> torch.Tensor:
    """计算合成特征梯度与真实特征梯度之间的距离。

    Args:
        gw_syn: 合成特征在分类器上的梯度列表。
        gw_real: 真实数据梯度列表。
        args: 需包含 device 与 dis_metric 属性。

    Returns:
        标量损失张量。
    """
    distance = torch.tensor(0.0, device=args.device)

    if args.dis_metric == 'ours':
        for real_grad, syn_grad in zip(gw_real, gw_syn):
            distance += distance_wb(real_grad, syn_grad)
    elif args.dis_metric in ('mse', 'cos'):
        real_vec = torch.cat([grad.reshape(-1) for grad in gw_real], dim=0)
        syn_vec = torch.cat([grad.reshape(-1) for grad in gw_syn], dim=0)
        if args.dis_metric == 'mse':
            distance = torch.sum((syn_vec - real_vec) ** 2)
        else:
            denominator = torch.norm(real_vec) * torch.norm(syn_vec) + 0.000001
            distance = 1 - torch.sum(real_vec * syn_vec) / denominator
    else:
        raise ValueError(f'未知的距离度量: {args.dis_metric}')

    return distance


def distance_wb(real_grad: torch.Tensor, syn_grad: torch.Tensor) -> torch.Tensor:
    """按权重层形状计算标准化后的梯度差异。"""
    shape = real_grad.shape
    if len(shape) == 4:  # 卷积层: out * in * h * w
        real_grad = real_grad.reshape(shape[0], shape[1] * shape[2] * shape[3])
        syn_grad = syn_grad.reshape(shape[0], shape[1] * shape[2] * shape[3])
    elif len(shape) == 3:  # LayerNorm: C * h * w
        real_grad = real_grad.reshape(shape[0], shape[1] * shape[2])
        syn_grad = syn_grad.reshape(shape[0], shape[1] * shape[2])
    elif len(shape) == 2:  # 线性层: out * in，无需变形
        pass
    elif len(shape) == 1:  # BatchNorm / GroupNorm bias: C
        real_grad = real_grad.reshape(1, shape[0])
        syn_grad = syn_grad.reshape(1, shape[0])

    denominator = torch.norm(real_grad, dim=-1) * torch.norm(syn_grad, dim=-1) + 0.000001
    return torch.sum(1 - torch.sum(real_grad * syn_grad, dim=-1) / denominator)
