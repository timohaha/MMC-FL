"""可微 Siamese 数据增强（Differentiable Siamese Augmentation）。"""

import numpy as np
import torch
import torch.nn.functional as F


class ParamDiffAug:
    """可微增强的超参数集合。"""

    def __init__(self):
        self.aug_mode = 'S'  # 'M' 多种增强 / 'S' 单种增强
        self.prob_flip = 0.5
        self.ratio_scale = 1.2
        self.ratio_rotate = 15.0
        self.ratio_crop_pad = 0.125
        self.ratio_cutout = 0.5
        self.ratio_noise = 0.05
        self.brightness = 1.0
        self.saturation = 2.0
        self.contrast = 0.5


def _meshgrid_ij(*tensors):
    """跨 PyTorch 版本兼容的 meshgrid（始终使用 ij 索引顺序）。"""
    try:
        return torch.meshgrid(*tensors, indexing='ij')
    except TypeError:  # PyTorch < 1.10 不支持 indexing 参数，默认即为 ij
        return torch.meshgrid(*tensors)


def set_seed_diff_aug(param: ParamDiffAug) -> None:
    """设置增强随机种子，并在 Siamese 模式下递增。"""
    if param.latestseed == -1:
        return
    torch.random.manual_seed(param.latestseed)
    param.latestseed += 1


def DiffAugment(x, strategy: str = '', seed: int = -1, param: ParamDiffAug = None):
    """对输入张量执行可微数据增强。

    Args:
        x: 形状为 [N, C, H, W] 的图像张量。
        strategy: 以下划线连接的增强策略名。
        seed: >=0 时启用 Siamese 增强（同一批次使用相同变换）。
        param: 增强参数对象。
    """
    param.Siamese = seed != -1
    param.latestseed = seed

    if strategy in ('None', 'none', ''):
        return x

    if param.aug_mode == 'M':
        for name in strategy.split('_'):
            for augment_fn in AUGMENT_FNS[name]:
                x = augment_fn(x, param)
    elif param.aug_mode == 'S':
        policies = strategy.split('_')
        set_seed_diff_aug(param)
        name = policies[torch.randint(0, len(policies), size=(1,)).item()]
        for augment_fn in AUGMENT_FNS[name]:
            x = augment_fn(x, param)
    else:
        raise ValueError(f'未知的增强模式: {param.aug_mode}')

    return x.contiguous()


def rand_scale(x, param: ParamDiffAug):
    """随机缩放。"""
    ratio = param.ratio_scale
    set_seed_diff_aug(param)
    sx = torch.rand(x.shape[0]) * (ratio - 1.0 / ratio) + 1.0 / ratio
    set_seed_diff_aug(param)
    sy = torch.rand(x.shape[0]) * (ratio - 1.0 / ratio) + 1.0 / ratio
    theta = [[[sx[i], 0, 0], [0, sy[i], 0]] for i in range(x.shape[0])]
    theta = torch.tensor(theta, dtype=torch.float)
    if param.Siamese:
        theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape).to(x.device)
    return F.grid_sample(x, grid)


def rand_rotate(x, param: ParamDiffAug):
    """随机旋转。"""
    ratio = param.ratio_rotate
    set_seed_diff_aug(param)
    theta = (torch.rand(x.shape[0]) - 0.5) * 2 * ratio / 180 * float(np.pi)
    theta = [[[torch.cos(theta[i]), torch.sin(-theta[i]), 0],
              [torch.sin(theta[i]), torch.cos(theta[i]), 0]] for i in range(x.shape[0])]
    theta = torch.tensor(theta, dtype=torch.float)
    if param.Siamese:
        theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape).to(x.device)
    return F.grid_sample(x, grid)


def rand_flip(x, param: ParamDiffAug):
    """随机水平翻转。"""
    set_seed_diff_aug(param)
    random_flip = torch.rand(x.size(0), 1, 1, 1, device=x.device)
    if param.Siamese:
        random_flip[:] = random_flip[0]
    return torch.where(random_flip < param.prob_flip, x.flip(3), x)


def rand_brightness(x, param: ParamDiffAug):
    """随机亮度扰动。"""
    set_seed_diff_aug(param)
    random_b = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.Siamese:
        random_b[:] = random_b[0]
    return x + (random_b - 0.5) * param.brightness


def rand_saturation(x, param: ParamDiffAug):
    """随机饱和度扰动。"""
    x_mean = x.mean(dim=1, keepdim=True)
    set_seed_diff_aug(param)
    random_s = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.Siamese:
        random_s[:] = random_s[0]
    return (x - x_mean) * (random_s * param.saturation) + x_mean


def rand_contrast(x, param: ParamDiffAug):
    """随机对比度扰动。"""
    x_mean = x.mean(dim=[1, 2, 3], keepdim=True)
    set_seed_diff_aug(param)
    random_c = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.Siamese:
        random_c[:] = random_c[0]
    return (x - x_mean) * (random_c + param.contrast) + x_mean


def rand_crop(x, param: ParamDiffAug):
    """随机平移裁剪（先填充再裁剪）。"""
    ratio = param.ratio_crop_pad
    shift_x = int(x.size(2) * ratio + 0.5)
    shift_y = int(x.size(3) * ratio + 0.5)
    set_seed_diff_aug(param)
    translation_x = torch.randint(-shift_x, shift_x + 1, size=[x.size(0), 1, 1], device=x.device)
    set_seed_diff_aug(param)
    translation_y = torch.randint(-shift_y, shift_y + 1, size=[x.size(0), 1, 1], device=x.device)
    if param.Siamese:
        translation_x[:] = translation_x[0]
        translation_y[:] = translation_y[0]

    grid_batch, grid_x, grid_y = _meshgrid_ij(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(x.size(2), dtype=torch.long, device=x.device),
        torch.arange(x.size(3), dtype=torch.long, device=x.device),
    )
    grid_x = torch.clamp(grid_x + translation_x + 1, 0, x.size(2) + 1)
    grid_y = torch.clamp(grid_y + translation_y + 1, 0, x.size(3) + 1)
    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x, grid_y].permute(0, 3, 1, 2)


def rand_cutout(x, param: ParamDiffAug):
    """随机遮挡图像块。"""
    ratio = param.ratio_cutout
    cutout_size = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    set_seed_diff_aug(param)
    offset_x = torch.randint(0, x.size(2) + (1 - cutout_size[0] % 2),
                             size=[x.size(0), 1, 1], device=x.device)
    set_seed_diff_aug(param)
    offset_y = torch.randint(0, x.size(3) + (1 - cutout_size[1] % 2),
                             size=[x.size(0), 1, 1], device=x.device)
    if param.Siamese:
        offset_x[:] = offset_x[0]
        offset_y[:] = offset_y[0]

    grid_batch, grid_x, grid_y = _meshgrid_ij(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(cutout_size[0], dtype=torch.long, device=x.device),
        torch.arange(cutout_size[1], dtype=torch.long, device=x.device),
    )
    grid_x = torch.clamp(grid_x + offset_x - cutout_size[0] // 2, min=0, max=x.size(2) - 1)
    grid_y = torch.clamp(grid_y + offset_y - cutout_size[1] // 2, min=0, max=x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[grid_batch, grid_x, grid_y] = 0
    return x * mask.unsqueeze(1)


AUGMENT_FNS = {
    'color': [rand_brightness, rand_saturation, rand_contrast],
    'crop': [rand_crop],
    'cutout': [rand_cutout],
    'flip': [rand_flip],
    'scale': [rand_scale],
    'rotate': [rand_rotate],
}
