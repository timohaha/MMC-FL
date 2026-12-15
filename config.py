"""全局配置与命令行参数解析。"""

import argparse
import os

from dataset.diff_aug import ParamDiffAug

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURE_DIM = 256  # ResNetCifar(scaling=4) 输出的特征维度


def args_parser():
    """解析训练超参数，并附加快照增强所需参数对象。"""
    parser = argparse.ArgumentParser(description="CReFF 联邦学习训练配置")

    # 数据路径
    parser.add_argument('--path_cifar10', type=str,
                        default=os.path.join(PROJECT_DIR, 'data/cifar10/'))
    parser.add_argument('--path_cifar100', type=str,
                        default=os.path.join(PROJECT_DIR, 'data/cifar100/'))

    # 联邦学习基本设置
    parser.add_argument('--num_classes', type=int, default=100,
                        help='类别总数')
    parser.add_argument('--num_clients', type=int, default=20,
                        help='客户端总数')
    parser.add_argument('--num_online_clients', type=int, default=12,
                        help='每轮参与训练的客户端数')
    parser.add_argument('--num_rounds', type=int, default=300,
                        help='通信轮数')

    # 本地训练
    parser.add_argument('--num_epochs_local_training', type=int, default=10,
                        help='本地训练轮数')
    parser.add_argument('--batch_size_local_training', type=int, default=32,
                        help='本地训练批大小')
    parser.add_argument('--lr_local_training', type=float, default=0.1,
                        help='客户端本地学习率')

    # 联邦特征匹配与分类器重训练
    parser.add_argument('--match_epoch', type=int, default=100,
                        help='联邦特征优化轮数')
    parser.add_argument('--crt_epoch', type=int, default=300,
                        help='分类器重训练轮数')
    parser.add_argument('--batch_real', type=int, default=32,
                        help='计算真实特征梯度的批大小')
    parser.add_argument('--num_of_feature', type=int, default=100,
                        help='每类的联邦特征数量')
    parser.add_argument('--lr_feature', type=float, default=0.1,
                        help='联邦特征优化学习率')
    parser.add_argument('--lr_net', type=float, default=0.01,
                        help='分类器重训练学习率')
    parser.add_argument('--batch_size_test', type=int, default=500,
                        help='测试批大小')

    # 数据异质性与长尾分布
    parser.add_argument('--non_iid_alpha', type=float, default=0.5,
                        help='Dirichlet 参数，控制数据异质性程度')
    parser.add_argument('--imb_type', type=str, default='exp',
                        help='长尾不平衡类型')
    parser.add_argument('--imb_factor', type=float, default=0.1,
                        help='长尾不平衡因子')

    # 优化与复现
    parser.add_argument('--device', type=str, default='cuda',
                        help='训练设备，如 cuda 或 cpu')
    parser.add_argument('--seed', type=int, default=7,
                        help='随机种子')
    parser.add_argument('--save_path', type=str,
                        default=os.path.join(PROJECT_DIR, 'results/'),
                        help='结果保存目录')

    # 梯度匹配
    parser.add_argument('--dis_metric', type=str, default='ours',
                        help='距离度量：ours / mse / cos')
    parser.add_argument('--method', type=str, default='DSA',
                        help='数据增强方法：DC / DSA')
    parser.add_argument('--dsa_strategy', type=str,
                        default='color_crop_cutout_flip_scale_rotate',
                        help='可微 Siamese 增强策略')
    parser.add_argument('--use_creff', action='store_true', default=False,
                        help='基线脚本是否启用完整 CReFF 流程（梯度匹配与分类器重训练）')

    # 其他联邦方法的超参数（保留以便对比实验）
    parser.add_argument('--mu', type=float, default=0.01,
                        help='FedProx 近端项系数')
    parser.add_argument('--init_belta', type=float, default=0.97,
                        help='FedAvgM 动量系数')

    # 改进方法：FedCross 风格交叉聚合
    parser.add_argument('--enable_fedcross_style', type=lambda value: value.lower() in ('true', '1', 'yes'),
                        default=True, help='是否启用基于相似度的客户端模型交叉聚合')
    parser.add_argument('--cross_alpha', type=float, default=0.5,
                        help='交叉聚合系数')

    # 改进方法：Balanced Softmax + Synthetic Simplex ETF
    parser.add_argument('--num_syn_per_class', type=int, default=128,
                        help='每个缺失类别的合成特征数量')
    parser.add_argument('--etf_alpha', type=float, default=1.0,
                        help='合成特征沿 ETF 原型的强度')
    parser.add_argument('--etf_sigma', type=float, default=0.01,
                        help='合成特征噪声标准差')
    parser.add_argument('--T', type=float, default=1.0,
                        help='知识蒸馏温度')
    parser.add_argument('--lambda_syn', type=float, default=1.0,
                        help='合成 ETF 蒸馏损失权重')

    args = parser.parse_args()
    args.dsa_param = ParamDiffAug()
    args.dsa = args.method == 'DSA'
    return args
