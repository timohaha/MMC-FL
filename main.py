import copy
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import transforms
from tqdm import tqdm

from augmentation.auto_augment import CIFAR10Policy
from config import CIFAR_MEAN, CIFAR_STD, FEATURE_DIM, args_parser
from dataset.data_utils import Indices2Dataset, classify_label, show_clients_data_distribution
from dataset.dirichlet import clients_indices
from dataset.long_tail import train_long_tail
from models.resnet_cifar import ResNetCifar


def set_random_seed(seed: int) -> None:
    """固定所有随机源，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Global:
    """服务器端：联邦特征、全局模型与模型聚合。"""

    def __init__(self, num_classes: int, device: str, args, num_of_feature: int):
        self.device = device
        self.num_classes = num_classes
        self.args = args
        self.num_of_feature = num_of_feature

        # FedCross 风格交叉聚合超参数
        self.enable_fedcross_style = args.enable_fedcross_style
        self.cross_alpha = args.cross_alpha

        # 联邦特征及其标签：每类 num_of_feature 个 256 维特征
        self.feature_syn = torch.randn(
            size=(num_classes * num_of_feature, FEATURE_DIM),
            dtype=torch.float, requires_grad=True, device=device,
        )
        self.label_syn = torch.tensor(
            [np.ones(num_of_feature) * i for i in range(num_classes)],
            dtype=torch.long, device=device,
        ).view(-1)

        self.optimizer_feature = SGD([self.feature_syn], lr=args.lr_feature)
        self.criterion = CrossEntropyLoss().to(device)
        self.syn_model = ResNetCifar(
            resnet_size=8, scaling=4, save_activations=False,
            num_classes=num_classes,
        ).to(device)

    @staticmethod
    def _flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """将 state_dict 展平为一维向量，用于计算模型间相似度。"""
        tensors = [tensor.view(-1) for tensor in state_dict.values()
                   if isinstance(tensor, torch.Tensor)]
        if not tensors:
            return torch.tensor(0.0)
        return torch.cat(tensors, dim=0)

    def _calculate_similarity_matrix(
        self, local_params: List[Dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        """计算客户端模型参数之间的余弦相似度矩阵。"""
        flat_models = [
            self._flatten_state_dict(params).detach().cpu() for params in local_params
        ]
        flat_models = [vector / (vector.norm(p=2) + 1e-12) for vector in flat_models]

        num_models = len(flat_models)
        similarity = torch.zeros(num_models, num_models)
        for i in range(num_models):
            for j in range(i):
                score = torch.dot(flat_models[i], flat_models[j])
                similarity[i, j] = score
                similarity[j, i] = score
            similarity[i, i] = 1.0
        return similarity

    def _cross_aggregate_local_models(
        self, local_params: List[Dict[str, torch.Tensor]], similarity: torch.Tensor
    ) -> List[Dict[str, torch.Tensor]]:
        """将每个本地模型与其最相似邻居做线性混合。"""
        mixed_models = []
        for index, params in enumerate(local_params):
            most_similar, max_similarity = None, -1.0
            for other in range(len(local_params)):
                if other != index and similarity[index, other] > max_similarity:
                    max_similarity = similarity[index, other]
                    most_similar = other

            if most_similar is None:  # 只有一个客户端时不做交叉
                mixed_models.append(copy.deepcopy(params))
                continue

            neighbour = local_params[most_similar]
            mixed = {}
            for name, value in params.items():
                if not isinstance(value, torch.Tensor):
                    mixed[name] = copy.deepcopy(value)
                else:
                    mixed[name] = (
                        self.cross_alpha * value
                        + (1.0 - self.cross_alpha) * neighbour[name]
                    )
            mixed_models.append(mixed)
        return mixed_models

    def initialize_for_model_fusion(
        self, local_params: List[Dict[str, torch.Tensor]], local_sizes: List[int]
    ) -> Dict[str, torch.Tensor]:
        """FedAvg 聚合，可选先执行 FedCross 风格交叉聚合。"""
        if self.enable_fedcross_style and len(local_params) > 1:
            similarity = self._calculate_similarity_matrix(local_params)
            params_for_fedavg = self._cross_aggregate_local_models(local_params, similarity)
        else:
            params_for_fedavg = local_params

        global_params = copy.deepcopy(params_for_fedavg[0])
        total_size = sum(local_sizes)
        for name in params_for_fedavg[0]:
            weighted = [
                params[name] * size
                for params, size in zip(params_for_fedavg, local_sizes)
            ]
            global_params[name] = sum(weighted) / total_size
        return global_params

    def global_eval(self, fedavg_params, data_test, batch_size_test: int) -> float:
        """在全局测试集上评估模型准确率。"""
        self.syn_model.load_state_dict(fedavg_params)
        self.syn_model.eval()
        with torch.no_grad():
            test_loader = DataLoader(data_test, batch_size_test)
            correct = 0
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                _, outputs = self.syn_model(images)
                predicts = torch.max(outputs, -1)[1]
                correct += torch.eq(predicts.cpu(), labels.cpu()).sum().item()
        return correct / len(data_test)

    def download_params(self):
        """返回当前全局模型参数。"""
        return self.syn_model.state_dict()


class Local:
    """客户端：Balanced Softmax + Synthetic Simplex ETF + 梯度掩码本地训练。"""

    def __init__(self, data_client, class_list: List[int], args, num_classes: int):
        self.data_client = data_client
        self.device = args.device
        self.num_classes = num_classes

        # Balanced Softmax 所需的每类样本数向量 n_c
        self.class_counts = torch.tensor(class_list, dtype=torch.float32, device=self.device)
        self.class_counts[self.class_counts <= 0] = 1.0  # 避免 log(0)
        self.criterion = self.balanced_softmax_loss

        self.local_model = ResNetCifar(
            resnet_size=8, scaling=4, save_activations=False,
            num_classes=num_classes,
        ).to(self.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

        # Row-wise Gradient Masking：存在样本的类对应行置 1
        self.active_mask = torch.zeros(num_classes, dtype=torch.float32, device=self.device)
        for index, count in enumerate(class_list):
            if count > 0 and index < num_classes:
                self.active_mask[index] = 1.0
        self.active_mask_2d = self.active_mask.view(-1, 1)

        # Synthetic Simplex ETF 原型
        classifier_weight = self.local_model.classifier.weight
        _, dim = classifier_weight.shape
        self.etf_prototypes = F.normalize(torch.randn(num_classes, dim, device=self.device),
                                          p=2, dim=1)

        self.num_syn_per_class = args.num_syn_per_class
        self.etf_alpha = args.etf_alpha
        self.etf_sigma = args.etf_sigma
        self.temperature = args.T
        self.lambda_syn = args.lambda_syn

    def balanced_softmax_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Balanced Softmax Cross-Entropy: p_c ∝ exp(z_c + log(n_c))。"""
        logits_bs = logits + self.class_counts.log().unsqueeze(0)
        return F.cross_entropy(logits_bs, labels)

    def local_train(self, args, global_params):
        """执行本地训练，返回更新后的模型参数。"""
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])

        self.local_model.load_state_dict(global_params)
        self.local_model.train()

        # 缓存全局分类器权重作为 teacher
        teacher_weight = global_params['classifier.weight'].to(self.device).detach().clone()
        teacher_bias = None
        if 'classifier.bias' in global_params:
            teacher_bias = global_params['classifier.bias'].to(self.device).detach().clone()

        for _ in range(args.num_epochs_local_training):
            data_loader = DataLoader(self.data_client,
                                     batch_size=args.batch_size_local_training,
                                     shuffle=True)
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                images = transform_train(images)

                # 1) 监督损失与梯度
                self.optimizer.zero_grad()
                _, outputs = self.local_model(images)
                supervision_loss = self.criterion(outputs, labels)
                supervision_loss.backward(retain_graph=True)

                classifier_weight = self.local_model.classifier.weight
                grad_supervision = classifier_weight.grad.detach().clone()

                # 2) Synthetic Simplex ETF 蒸馏损失
                missing = (self.active_mask == 0).nonzero(as_tuple=False).view(-1)
                if missing.numel() > 0 and self.lambda_syn > 0:
                    prototypes = self.etf_prototypes[missing]
                    synthetic = prototypes.repeat_interleave(self.num_syn_per_class, dim=0)
                    synthetic = (self.etf_alpha * synthetic
                                 + torch.randn_like(synthetic) * self.etf_sigma)

                    with torch.no_grad():
                        teacher_logits = F.linear(synthetic, teacher_weight, teacher_bias)
                        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)

                    local_bias = (self.local_model.classifier.bias
                                  if hasattr(self.local_model.classifier, 'bias') else None)
                    student_logits = F.linear(synthetic, classifier_weight, local_bias)
                    student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
                    syn_loss = F.kl_div(student_log_probs, teacher_probs,
                                        reduction='batchmean') * (self.temperature ** 2)

                    grad_synthetic = torch.autograd.grad(
                        self.lambda_syn * syn_loss, classifier_weight,
                        retain_graph=False, create_graph=False,
                    )[0].detach()
                else:
                    grad_synthetic = torch.zeros_like(classifier_weight)

                # 3) RGM：按活跃掩码组合分类器梯度
                with torch.no_grad():
                    classifier_weight.grad.copy_(
                        self.active_mask_2d * grad_supervision
                        + (1.0 - self.active_mask_2d) * grad_synthetic
                    )

                # 4) 参数更新
                self.optimizer.step()

        return self.local_model.state_dict()


def fed_ours(args=None) -> None:
    """运行改进方法的完整训练流程。"""
    if args is None:
        args = args_parser()
    print('imb_factor:{ib}, non_iid:{non_iid}\n'
          'lr_net:{lr_net}, lr_feature:{lr_feature}, num_of_feature:{num_of_feature}\n'
          'match_epoch:{match_epoch}, re_training_epoch:{crt_epoch}\n'.format(
              ib=args.imb_factor, non_iid=args.non_iid_alpha,
              lr_net=args.lr_net, lr_feature=args.lr_feature,
              num_of_feature=args.num_of_feature,
              match_epoch=args.match_epoch, crt_epoch=args.crt_epoch,
          ))

    random_state = np.random.RandomState(args.seed)

    transform_train = transforms.Compose([
        CIFAR10Policy(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    data_train = datasets.CIFAR100(args.path_cifar100, train=True,
                                   download=True, transform=transform_train)
    data_test = datasets.CIFAR100(args.path_cifar100, train=False,
                                  transform=transform_test)

    label_to_indices = classify_label(data_train, args.num_classes)
    _, long_tail_indices = train_long_tail(
        copy.deepcopy(label_to_indices), args.num_classes,
        args.imb_factor, args.imb_type,
    )
    client_to_indices = clients_indices(
        copy.deepcopy(long_tail_indices), args.num_classes,
        args.num_clients, args.non_iid_alpha, args.seed,
    )
    client_class_counts = show_clients_data_distribution(
        data_train, client_to_indices, args.num_classes,
    )

    global_model = Global(args.num_classes, args.device, args, args.num_of_feature)
    all_clients = list(range(args.num_clients))
    indices_to_data = Indices2Dataset(data_train)

    round_accuracies = []
    best_accuracy, best_round, best_params = -1.0, -1, None

    for round_index in tqdm(range(1, args.num_rounds + 1), desc='server-training'):
        global_params = global_model.download_params()
        online_clients = random_state.choice(
            all_clients, args.num_online_clients, replace=False
        )

        local_params_list, local_sizes = [], []
        for client in online_clients:
            indices_to_data.load(client_to_indices[client])
            data_client = indices_to_data
            local_sizes.append(len(data_client))

            local_model = Local(
                data_client=data_client,
                class_list=client_class_counts[client],
                args=args,
                num_classes=args.num_classes,
            )
            local_params = local_model.local_train(args, copy.deepcopy(global_params))
            local_params_list.append(copy.deepcopy(local_params))

        fedavg_params = global_model.initialize_for_model_fusion(local_params_list, local_sizes)
        accuracy = global_model.global_eval(fedavg_params, data_test, args.batch_size_test)
        round_accuracies.append(accuracy)

        if accuracy > best_accuracy:
            best_accuracy, best_round = accuracy, round_index
            best_params = copy.deepcopy(fedavg_params)

        global_model.syn_model.load_state_dict(copy.deepcopy(fedavg_params))
        print(f'Round {round_index}, acc={accuracy:.4f}, '
              f'best={best_accuracy:.4f} (round {best_round})')

    print('All training acc:', round_accuracies)
    print(f'Best acc = {best_accuracy:.4f}, at round {best_round}')

    results_dir = Path(args.save_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        'round': list(range(1, len(round_accuracies) + 1)),
        'acc': round_accuracies,
    }).to_csv(results_dir / 're_trained_all_rounds_acc.csv', index=False)
    print(f'Saved all round acc to {results_dir / "re_trained_all_rounds_acc.csv"}')

    if best_params is not None:
        torch.save(best_params, results_dir / 'best_global_params.pth')
        print(f'Saved best global params to {results_dir / "best_global_params.pth"}')


if __name__ == '__main__':
    args = args_parser()
    set_random_seed(args.seed)
    fed_ours(args)
