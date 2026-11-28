"""
data.py
-------
CIFAR-10 数据预处理与 DataLoader 构建（本地数据版，不联网下载）。

数据默认位于 ./data（在 D:\\CVLearning 下运行时即 D:\\CVLearning\\data）。
本模块会自动识别以下三种本地布局并整理成 torchvision 需要的结构：

    A) <data_root>/cifar-10-batches-py/{data_batch_1..5, test_batch, batches.meta}
       —— 标准布局，直接使用

    B) <data_root>/ 下直接放上述 7 个文件
       —— 自动移入 <data_root>/cifar-10-batches-py/ 后使用

    C) <data_root>/cifar-10-python.tar.gz
       —— 自动解压后使用（压缩包内自带 cifar-10-batches-py 目录）

训练集使用标准增强（padding + 随机裁剪、随机水平翻转），
测试集只做 ToTensor 与标准化。
"""

import os
import shutil
import tarfile

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# CIFAR-10 逐通道均值与标准差，用于标准化
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# torchvision CIFAR10 期望的 7 个数据文件
_CIFAR_FILES = [
    "data_batch_1", "data_batch_2", "data_batch_3",
    "data_batch_4", "data_batch_5",
    "test_batch", "batches.meta",
]
_CIFAR_SUBDIR = "cifar-10-batches-py"


def build_transforms():
    """
    构造训练/测试图像变换。

    训练集:
        1. 四周各补 4 像素零填充，再随机裁剪回 32x32
        2. 随机水平翻转（概率 0.5）
        3. 转 Tensor 并标准化
    测试集:
        仅转 Tensor 并标准化，保证评估可复现。
    """
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    return train_tf, test_tf


def _ensure_cifar_layout(data_root: str) -> str:
    """
    确保 data_root 下满足 torchvision CIFAR10 期望的目录结构，
    返回应传给 datasets.CIFAR10 的 root。

    参数:
        data_root: 本地数据目录，例如 "./data" 或 "D:\\CVLearning\\data"

    返回:
        可直接传给 datasets.CIFAR10(root=...) 的路径
    """
    data_root = os.path.abspath(data_root)

    if not os.path.isdir(data_root):
        raise FileNotFoundError(
            f"数据目录不存在: {data_root}\n"
            f"请确认 CIFAR-10 数据已放在该路径下，"
            f"或在 train.py 中用 --data-root 指定正确路径。"
        )

    standard_dir = os.path.join(data_root, _CIFAR_SUBDIR)

    # ---- 情况 A：标准布局，直接可用 ----
    if os.path.isdir(standard_dir) and all(
        os.path.isfile(os.path.join(standard_dir, f)) for f in _CIFAR_FILES
    ):
        print(f"[data] 检测到标准布局: {standard_dir}")
        return data_root

    # ---- 情况 B：7 个文件扁平放在 data_root 下，自动整理 ----
    if all(os.path.isfile(os.path.join(data_root, f)) for f in _CIFAR_FILES):
        os.makedirs(standard_dir, exist_ok=True)
        for f in _CIFAR_FILES:
            shutil.move(os.path.join(data_root, f),
                        os.path.join(standard_dir, f))
        print(f"[data] 已将扁平存放的 CIFAR-10 文件整理到: {standard_dir}")
        return data_root

    # ---- 情况 C：只有 tar.gz，自动解压 ----
    tar_path = os.path.join(data_root, "cifar-10-python.tar.gz")
    if os.path.isfile(tar_path):
        print(f"[data] 正在解压 {tar_path} ...")
        with tarfile.open(tar_path, "r:gz") as tf:
            # Python 3.12+ 推荐传 filter="data" 避免安全警告；
            # 旧版本没有该参数，用 hasattr 做兼容。
            if hasattr(tarfile, "data_filter"):
                tf.extractall(data_root, filter="data")
            else:
                tf.extractall(data_root)
        if not os.path.isdir(standard_dir):
            raise RuntimeError(
                f"解压后仍未找到 {standard_dir}，请检查压缩包内容。"
            )
        print(f"[data] 解压完成: {standard_dir}")
        return data_root

    # ---- 都没匹配上：给出清晰提示 ----
    raise FileNotFoundError(
        f"未在 {data_root} 下找到可用的 CIFAR-10 数据。\n"
        f"请确保满足以下任一布局：\n"
        f"  A) {standard_dir}\\{{data_batch_1..5, test_batch, batches.meta}}\n"
        f"  B) {data_root} 下直接放 data_batch_1..5, test_batch, batches.meta\n"
        f"  C) {data_root}\\cifar-10-python.tar.gz\n"
    )


def get_dataloaders(data_root="./data", batch_size=128, num_workers=2):
    """
    构建 CIFAR-10 训练集与测试集的 DataLoader（使用本地数据，不下载）。

    参数:
        data_root:   数据所在目录，默认 "./data"
        batch_size:  批大小
        num_workers: DataLoader 工作进程数；Windows 下若报多进程错误可设 0

    返回:
        train_loader, test_loader
    """
    data_root = _ensure_cifar_layout(data_root)
    train_tf, test_tf = build_transforms()

    # download=False：只读本地数据，不会联网
    train_set = datasets.CIFAR10(
        root=data_root, train=True, download=False, transform=train_tf
    )
    test_set = datasets.CIFAR10(
        root=data_root, train=False, download=False, transform=test_tf
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,        # 丢弃最后不满的 batch，使各 epoch 迭代数固定
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader