# MMC-FL: Mind the Missing Classes for Federated Long-Tailed Learning

Official implementation of **"Rethinking Sparse Supervision on Federated Long-Tailed Learning"**.

> Yizhi Zhou, Junxiao Wang, Hong Yu, Heng Qi, Xin Xie, Miao Wang, Junfeng Wu  
> *Knowledge-Based Systems*, Volume 342, Article 115819, 2026  
> [DOI: 10.1016/j.knosys.2026.115819](https://doi.org/10.1016/j.knosys.2026.115819)

---

## Overview

Federated long-tailed learning (Fed-LT) usually assumes that every class is at least minimally present on most clients. In practice this assumption often fails: under global long-tail distributions and Dirichlet Non-IID partitions with small concentration parameters, **entire tail classes are completely absent on many clients**. We formalize this challenge as **sparse supervision**.

**MMC-FL** is a lightweight, classifier-centric framework that explicitly handles class absence with minimal overhead:

- **Client side — SE-RGM** (Simplex ETF-enhanced Row-wise Gradient Masking):
  - a row-wise gradient mask prevents gradients from observed head classes from corrupting the classifier rows of absent classes;
  - lightweight, **data-free synthetic features** derived from simplex ETF prototypes are used for knowledge distillation from the global classifier, injecting globally consistent supervision into completely missing classes;
  - Balanced Softmax corrects the local training objective under long-tailed class frequencies.

- **Server side — SCC** (Similarity-aware Classifier Collaboration):
  - client classifiers are selectively blended according to similarity before standard FedAvg is applied to the model backbone;
  - this stabilizes global optimization and refines tail-class decision boundaries **without extra communication cost**.

Extensive experiments on Fed-LT benchmarks show that MMC-FL consistently outperforms state-of-the-art methods in both overall and tail-class accuracy.

---

## Code structure

```
.
├── config.py                   # Hyperparameter configuration
├── main.py                     # MMC-FL training entry point
├── main_baseline.py            # Baseline / original CReFF implementation
├── dataset/
│   ├── data_utils.py           # Label-index partitioning, client statistics, dataset wrappers
│   ├── dirichlet.py            # Dirichlet Non-IID data partitioning
│   ├── long_tail.py            # Long-tailed distribution construction
│   ├── gradient_matching.py    # Gradient matching losses (DC / DSA)
│   ├── diff_aug.py             # Differentiable Siamese augmentation
│   └── imagenet_lt.py          # ImageNet-LT data loader
├── models/
│   ├── resnet_cifar.py         # ResNet-8 for CIFAR
│   └── resnet_imagenet.py      # ResNet-50/101/152 for ImageNet
├── augmentation/
│   ├── operations.py           # Basic image operations
│   └── auto_augment.py         # AutoAugment policies
├── requirements.txt
└── .gitignore
```

### Method-to-code mapping

| Paper component | Implementation |
| --- | --- |
| Row-wise gradient masking | `main.py` → `Local.active_mask`, `Local.local_train` |
| Simplex ETF synthetic supervision | `main.py` → `Local.etf_prototypes`, `Local.local_train` |
| Balanced Softmax | `main.py` → `Local.balanced_softmax_loss` |
| Similarity-aware classifier collaboration | `main.py` → `Global._calculate_similarity_matrix`, `Global._cross_aggregate_local_models` |
| FedAvg on the backbone | `main.py` → `Global.initialize_for_model_fusion` |
| CReFF baseline | `main_baseline.py` |

> Note: the similarity computation in this release is a cosine-similarity based implementation of the SCC mechanism; the paper describes the Gaussian-kernel variant.

---

## Requirements

```bash
pip install -r requirements.txt
```

Reference environment of the paper: Python 3.7.9, PyTorch 1.7.0, torchvision 0.8.1, CUDA 11.2. The code is compatible with newer PyTorch versions (`torch.meshgrid` is handled explicitly).

---

## Datasets

Datasets are **not** included in this repository. They are downloaded automatically on first run, or can be placed manually at:

```
data/cifar10/      # CIFAR-10 / CIFAR-10-LT
data/cifar100/     # CIFAR-100 / CIFAR-100-LT
```

For ImageNet-LT, prepare the dataset and annotation files following `dataset/imagenet_lt.py`.

---

## Usage

MMC-FL on CIFAR-100-LT:

```bash
python main.py \
  --num_classes 100 \
  --num_clients 20 \
  --num_online_clients 12 \
  --num_rounds 300 \
  --imb_factor 0.1 \
  --non_iid_alpha 0.5
```

Baseline (CIFAR-10-LT):

```bash
python main_baseline.py --num_classes 10 --num_rounds 300
```

The full CReFF pipeline (gradient matching + classifier re-training) in the baseline script can be enabled with `--use_creff`.

Results (per-round accuracy CSV and best checkpoint) are written to `results/`, which is ignored by Git.

---

## Key arguments

| Argument | Description |
| --- | --- |
| `num_classes` | Number of classes |
| `num_clients` | Total number of clients |
| `num_online_clients` | Clients participating per round |
| `num_rounds` | Number of communication rounds |
| `num_epochs_local_training` | Local training epochs |
| `batch_size_local_training` | Local batch size |
| `lr_local_training` | Local learning rate |
| `non_iid_alpha` | Dirichlet concentration parameter (degree of heterogeneity) |
| `imb_factor` | Degree of long-tail imbalance |
| `num_syn_per_class` | Number of synthetic features per missing class |
| `etf_alpha`, `etf_sigma` | Strength and noise of ETF synthetic features |
| `T`, `lambda_syn` | Distillation temperature and loss weight |
| `enable_fedcross_style`, `cross_alpha` | SCC switch and mixing coefficient |

---

## Citation

If you use this code, please cite:

```bibtex
@article{zhou2026rethinking,
  title = {Rethinking sparse supervision on federated long-tailed learning},
  author = {Zhou, Yizhi and Wang, Junxiao and Yu, Hong and Qi, Heng and Xie, Xin and Wang, Miao and Wu, Junfeng},
  journal = {Knowledge-Based Systems},
  volume = {342},
  pages = {115819},
  year = {2026},
  publisher = {Elsevier},
  doi = {10.1016/j.knosys.2026.115819}
}
```
