"""
小型的 CIFAR-10 版 ResNet-20（约 0.27M 参数）的模型定义、训练与测试。

模型结构参考 He et al. 原论文为 CIFAR 设计的 6n+2 层版本：
    conv3x3 -> stage1(16ch, 3 blocks) -> stage2(32ch, 3 blocks)
            -> stage3(64ch, 3 blocks) -> GAP -> FC(10)

用法示例:
    python train.py                     # 默认训练 160 个 epoch
    python train.py --epochs 40         # 快速验证
    python train.py --num-workers 0     # Windows 下若报多进程错误可用

数据预处理在 data.py 中定义。
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR

from data import get_dataloaders


# =====================================================================
# 1. 模型定义
# =====================================================================

class BasicBlock(nn.Module):
    """
    ResNet 基础残差块 (BasicBlock)。

    结构:
        x -> conv3x3 -> BN -> ReLU -> conv3x3 -> BN -> (+ x) -> ReLU

    当输入输出通道数不同，或需要下采样(stride=2)时，
    捷径分支用 1x1 卷积 + BN 做投影，使维度可以相加。
    """

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()

        # 主分支：两个 3x3 卷积，bias=False 因为后面跟 BN
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)

        # 捷径分支：维度一致时直接用恒等映射
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            # 维度不一致时用 1x1 卷积投影到相同通道数/空间尺寸
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)   # 残差相加（先加再激活）
        return F.relu(out)


class SmallResNet(nn.Module):
    """
    适配 32x32 输入的小型 ResNet。

    与 ImageNet 版 ResNet-18 的差异:
        - 首个卷积为 3x3 stride=1，且不做 maxpool，保留 32x32 的空间分辨率
        - 只做三次 stride=2 下采样（16x16 -> 8x8 -> 4x4）
        - 末端使用全局平均池化 + 单个全连接分类头
    """

    def __init__(self, block, num_blocks, num_classes: int = 10):
        super().__init__()
        self.in_planes = 16   # 当前 stage 的输入通道数，随网络加深而更新

        # 首层: 3 -> 16 通道，32x32 保持不变
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 三个残差 stage，通道数 16 -> 32 -> 64，每进入新 stage 空间尺寸减半
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)   # 全局平均池化到 1x1
        self.fc = nn.Linear(64, num_classes)

        self._init_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        """
        构建一个 stage：由 num_blocks 个残差块组成。
        只有第一个块使用 stride 指定的下采样，其余块 stride=1。
        """
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _init_weights(self):
        """卷积层使用 Kaiming 初始化，BN 权重置 1、偏置置 0。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))   # [B,16,32,32]
        out = self.layer1(out)                  # [B,16,32,32]
        out = self.layer2(out)                  # [B,32,16,16]
        out = self.layer3(out)                  # [B,64, 8, 8]
        out = self.avgpool(out)                 # [B,64, 1, 1]
        out = torch.flatten(out, 1)             # [B,64]
        return self.fc(out)                     # [B,10]


def resnet20(num_classes: int = 10) -> SmallResNet:
    """CIFAR 版 ResNet-20（每个 stage 3 个 BasicBlock，共 20 层可学习层）。"""
    return SmallResNet(BasicBlock, [3, 3, 3], num_classes)


# =====================================================================
# 2. 训练 / 评估函数
# =====================================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    训练一个 epoch，返回该 epoch 的平均 loss 与准确率。
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device, non_blocking=True), \
                          targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item() * inputs.size(0)
        pred = outputs.argmax(dim=1)
        correct += (pred == targets).sum().item()
        total += targets.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    在给定数据集上评估，返回平均 loss 与准确率（不计算梯度）。
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device, non_blocking=True), \
                          targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * inputs.size(0)
        pred = outputs.argmax(dim=1)
        correct += (pred == targets).sum().item()
        total += targets.size(0)

    return total_loss / total, correct / total


# =====================================================================
# 3. 参数解析与主流程
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="在 CIFAR-10 上训练 SmallResNet (ResNet-20)"
    )
    parser.add_argument("--data-root", type=str, default="./data",
                        help="数据集下载/存放目录")
    parser.add_argument("--out-dir", type=str, default="./checkpoints",
                        help="模型保存目录")
    parser.add_argument("--epochs", type=int, default=160,
                        help="训练总 epoch 数")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1,
                        help="SGD 初始学习率")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--milestones", type=str, default="82,123",
                        help="学习率衰减的 epoch 节点，逗号分隔")
    parser.add_argument("--num-workers", type=int, default=2,
                        help="DataLoader 工作进程数，Windows 下建议设为 0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    """固定随机种子，保证结果尽量可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- 数据 ----------
    train_loader, test_loader = get_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Train batches: {len(train_loader)}, "
          f"Test batches: {len(test_loader)}")

    # ---------- 模型 / 损失 / 优化器 ----------
    model = resnet20(num_classes=10).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.3f} M")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    # 在指定 epoch 将学习率乘以 0.1（MultiStepLR 在 epoch 结束时生效）
    milestones = [int(m) for m in args.milestones.split(",") if m.strip()]
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    # ---------- 训练循环 ----------
    best_acc = 0.0
    best_path = os.path.join(args.out_dir, "resnet20_best.pth")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )
        scheduler.step()

        # 保存测试准确率最高的模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), best_path)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"lr {lr_now:.4f} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
            f"test loss {test_loss:.4f} acc {test_acc:.2%} | "
            f"best {best_acc:.2%} | "
            f"{time.time() - t0:.1f}s"
        )

    # ---------- 用最佳模型做最终测试 ----------
    print(f"\nBest test accuracy during training: {best_acc:.2%}")
    print(f"Best model saved to: {best_path}")

    model.load_state_dict(torch.load(best_path, map_location=device))
    final_loss, final_acc = evaluate(model, test_loader, criterion, device)
    print(f"Reloaded best model -> test loss {final_loss:.4f}, "
          f"test acc {final_acc:.2%}")


if __name__ == "__main__":
    main()