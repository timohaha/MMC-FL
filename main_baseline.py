"""CReFF 基线训练入口。

默认执行 FedAvg + 本地训练 + 全局评估（与原 main_fedavg.py 行为一致）；
通过 --use_creff 可启用完整的 CReFF 流程：真实特征梯度匹配、
联邦特征优化与分类器重训练。
"""

import copy
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import transforms
from tqdm import tqdm

from config import CIFAR_MEAN, CIFAR_STD, FEATURE_DIM, args_parser
from dataset.data_utils import (Indices2Dataset, TensorDataset, classify_label,
                                get_class_num, show_clients_data_distribution)
from dataset.diff_aug import DiffAugment
from dataset.dirichlet import clients_indices
from dataset.gradient_matching import match_loss
from dataset.long_tail import train_long_tail
from main import set_random_seed
from models.resnet_cifar import ResNetCifar


class Global:
    """服务器端：联邦特征优化、分类器重训练与 FedAvg 聚合。"""

    def __init__(self, num_classes: int, device: str, args, num_of_feature: int):
        self.device = device
        self.num_classes = num_classes
        self.args = args
        self.num_of_feature = num_of_feature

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
        self.feature_net = nn.Linear(FEATURE_DIM, num_classes).to(device)

    def update_feature_syn(self, args, global_params, client_gradients: List[Dict]) -> None:
        """根据客户端上传的真实特征梯度优化联邦特征。"""
        feature_net_params = self.feature_net.state_dict()
        for name in reversed(global_params):
            if name == 'classifier.bias':
                feature_net_params['bias'] = global_params[name]
            if name == 'classifier.weight':
                feature_net_params['weight'] = global_params[name]
                break
        self.feature_net.load_state_dict(feature_net_params)
        self.feature_net.train()
        net_parameters = list(self.feature_net.parameters())

        # 按类别汇总各客户端梯度
        gradients_by_class = {c: [] for c in range(self.num_classes)}
        for client_gradient in client_gradients:
            for class_index, gradient in client_gradient.items():
                gradients_by_class[class_index].append(gradient)

        avg_gradients = {c: [] for c in range(args.num_classes)}
        for class_index in range(args.num_classes):
            gradients = gradients_by_class[class_index]
            if not gradients:
                continue
            weight = 1.0 / len(gradients)
            for param_index in range(2):
                avg_gradients[class_index].append(
                    sum(gradient[param_index] * weight for gradient in gradients)
                )

        for _ in range(args.match_epoch):
            feature_loss = torch.tensor(0.0, device=args.device)
            for class_index in range(args.num_classes):
                if not avg_gradients[class_index]:
                    continue
                features = self.feature_syn[
                    class_index * self.num_of_feature:(class_index + 1) * self.num_of_feature
                ].reshape(self.num_of_feature, FEATURE_DIM)
                labels = torch.ones((self.num_of_feature,), device=args.device,
                                    dtype=torch.long) * class_index
                outputs = self.feature_net(features)
                loss = self.criterion(outputs, labels)
                synthetic_gradients = torch.autograd.grad(
                    loss, net_parameters, create_graph=True
                )
                feature_loss += match_loss(synthetic_gradients,
                                           avg_gradients[class_index], args)
            self.optimizer_feature.zero_grad()
            feature_loss.backward()
            self.optimizer_feature.step()

    def feature_re_train(self, fedavg_params, batch_size: int):
        """在联邦特征上重训练分类器，返回分类器参数与替换后的全局参数。"""
        features = copy.deepcopy(self.feature_syn.detach())
        labels = copy.deepcopy(self.label_syn.detach())
        dataset = TensorDataset(features, labels)
        ft_model = nn.Linear(FEATURE_DIM, self.num_classes).to(self.device)
        optimizer = SGD(ft_model.parameters(), lr=self.args.lr_net)
        ft_model.train()

        for _ in range(self.args.crt_epoch):
            loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)
            for images, targets in loader:
                images, targets = images.to(self.device), targets.to(self.device)
                loss = self.criterion(ft_model(images), targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        ft_model.eval()
        feature_net_params = ft_model.state_dict()
        for name in reversed(fedavg_params):
            if name == 'classifier.bias':
                fedavg_params[name] = feature_net_params['bias']
            if name == 'classifier.weight':
                fedavg_params[name] = feature_net_params['weight']
                break
        return copy.deepcopy(ft_model.state_dict()), copy.deepcopy(fedavg_params)

    def initialize_for_model_fusion(self, local_params: List[Dict], local_sizes: List[int]):
        """按样本数加权聚合本地模型（FedAvg）。"""
        global_params = copy.deepcopy(local_params[0])
        total_size = sum(local_sizes)
        for name in local_params[0]:
            global_params[name] = sum(
                params[name] * size for params, size in zip(local_params, local_sizes)
            ) / total_size
        return global_params

    def global_eval(self, fedavg_params, data_test, batch_size_test: int) -> float:
        """在全局测试集上评估准确率。"""
        self.syn_model.load_state_dict(fedavg_params)
        self.syn_model.eval()
        with torch.no_grad():
            loader = DataLoader(data_test, batch_size_test)
            correct = 0
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                _, outputs = self.syn_model(images)
                predicts = torch.max(outputs, -1)[1]
                correct += torch.eq(predicts.cpu(), labels.cpu()).sum().item()
        return correct / len(data_test)

    def download_params(self):
        return self.syn_model.state_dict()


class Local:
    """客户端：真实特征梯度计算与本地模型训练。"""

    def __init__(self, data_client, class_list: List[int], args):
        self.data_client = data_client
        self.device = args.device
        self.class_compose = class_list
        self.criterion = CrossEntropyLoss().to(args.device)
        self.local_model = ResNetCifar(
            resnet_size=8, scaling=4, save_activations=False,
            num_classes=args.num_classes,
        ).to(args.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

    def compute_gradient(self, global_params, args) -> Dict[int, List[torch.Tensor]]:
        """计算本地各类别的真实特征梯度。"""
        classes, per_class_counts = get_class_num(self.class_compose)

        images_all = torch.cat(
            [self.data_client[i][0].unsqueeze(0) for i in range(len(self.data_client))],
            dim=0,
        ).to(args.device)
        labels_all = torch.tensor([self.data_client[i][1] for i in range(len(self.data_client))],
                                  dtype=torch.long, device=args.device)

        indices_class = {class_index: [] for class_index in classes}
        for index, label in enumerate(labels_all.tolist()):
            indices_class[label].append(index)

        def get_images(class_index: int, count: int):
            shuffled = np.random.permutation(indices_class[class_index])[:count]
            return images_all[shuffled]

        self.local_model.load_state_dict(global_params)
        self.local_model.eval()
        self.local_model.classifier.train()
        net_parameters = list(self.local_model.classifier.parameters())
        criterion = CrossEntropyLoss().to(args.device)

        gradients_all = {class_index: [] for class_index in classes}
        for _ in range(10):
            for class_index, count in zip(classes, per_class_counts):
                real_images = get_images(class_index, args.batch_real)
                if args.dsa:
                    seed = int(time.time() * 1000) % 100000
                    real_images = DiffAugment(real_images, args.dsa_strategy,
                                              seed=seed, param=args.dsa_param)
                real_labels = torch.ones((real_images.shape[0],), device=args.device,
                                         dtype=torch.long) * class_index
                _, outputs = self.local_model(real_images)
                loss = criterion(outputs, real_labels)
                gradients = torch.autograd.grad(loss, net_parameters)
                gradients_all[class_index].append(
                    [gradient.detach().clone() for gradient in gradients]
                )

        gradient_avg = {class_index: [] for class_index in classes}
        for class_index in classes:
            gradients = gradients_all[class_index]
            weight = 1.0 / len(gradients)
            for param_index in range(len(gradients[0])):
                gradient_avg[class_index].append(
                    sum(item[param_index] * weight for item in gradients)
                )
        return gradient_avg

    def local_train(self, args, global_params):
        """执行本地训练，返回更新后的模型参数。"""
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
        self.local_model.load_state_dict(global_params)
        self.local_model.train()

        for _ in range(args.num_epochs_local_training):
            loader = DataLoader(self.data_client,
                                batch_size=args.batch_size_local_training,
                                shuffle=True)
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                images = transform_train(images)
                _, outputs = self.local_model(images)
                loss = self.criterion(outputs, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        return self.local_model.state_dict()


def creff_baseline(args=None) -> None:
    """运行基线方法的完整训练流程。"""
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
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    data_train = datasets.CIFAR10(args.path_cifar10, train=True,
                                  download=True, transform=transform)
    data_test = datasets.CIFAR10(args.path_cifar10, train=False, transform=transform)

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

    # 联邦特征分类器初始化，用于替换全局模型的分类头以计算特征梯度
    feature_classifier = nn.Linear(FEATURE_DIM, args.num_classes).to(args.device)
    syn_params = feature_classifier.state_dict()

    round_accuracies = []
    for round_index in tqdm(range(1, args.num_rounds + 1), desc='server-training'):
        global_params = global_model.download_params()
        syn_feature_params = copy.deepcopy(global_params)
        for name in reversed(syn_feature_params):
            if name == 'classifier.bias':
                syn_feature_params[name] = syn_params['bias']
            if name == 'classifier.weight':
                syn_feature_params[name] = syn_params['weight']
                break

        online_clients = random_state.choice(
            all_clients, args.num_online_clients, replace=False
        )
        client_gradients, local_params_list, local_sizes = [], [], []

        for client in online_clients:
            indices_to_data.load(client_to_indices[client])
            data_client = indices_to_data
            local_sizes.append(len(data_client))

            local_model = Local(data_client, client_class_counts[client], args)
            if args.use_creff:
                truth_gradient = local_model.compute_gradient(
                    copy.deepcopy(syn_feature_params), args
                )
                client_gradients.append(copy.deepcopy(truth_gradient))

            local_params = local_model.local_train(args, copy.deepcopy(global_params))
            local_params_list.append(copy.deepcopy(local_params))

        fedavg_params = global_model.initialize_for_model_fusion(local_params_list, local_sizes)

        if args.use_creff:
            global_model.update_feature_syn(
                args, copy.deepcopy(syn_feature_params), client_gradients
            )
            _, fedavg_params = global_model.feature_re_train(
                copy.deepcopy(fedavg_params), args.batch_size_local_training
            )

        accuracy = global_model.global_eval(fedavg_params, data_test, args.batch_size_test)
        round_accuracies.append(accuracy)
        global_model.syn_model.load_state_dict(copy.deepcopy(fedavg_params))
        if round_index % 10 == 0:
            print(f'Round {round_index}, acc={accuracy:.4f}')

    print(round_accuracies)
    results_dir = Path(args.save_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        'round': list(range(1, len(round_accuracies) + 1)),
        'acc': round_accuracies,
    }).to_csv(results_dir / 'baseline_round_acc.csv', index=False)
    print(f'Saved baseline result to {results_dir / "baseline_round_acc.csv"}')


if __name__ == '__main__':
    args = args_parser()
    set_random_seed(args.seed)
    creff_baseline(args)
