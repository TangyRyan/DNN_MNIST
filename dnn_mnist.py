import argparse
import csv
import os
import random

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import MODEL_REGISTRY, build_model, get_device


# 统一设置随机种子，保证可复现
def seed_everything(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 数据加载与预处理：返回训练集与测试集 DataLoader
# MNIST 均值 0.1307、标准差 0.3081
def get_dataloaders(batch_size: int, augment: bool, device: torch.device):
    normalize = transforms.Normalize((0.1307,), (0.3081,))

    # 训练集预处理：ToTensor + Normalize，且可选轻量数据增强
    train_transforms = [transforms.ToTensor(), normalize]
    if augment:
        train_transforms.insert(
            0,
            transforms.RandomAffine(
                degrees=10,
                translate=(0.08, 0.08),
                scale=(0.9, 1.1),
                fill=0,
            ),
        )

    test_transforms = transforms.Compose([transforms.ToTensor(), normalize])

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transforms.Compose(train_transforms),
    )
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=test_transforms,
    )

    # CUDA/MPS 都可以开启 pin_memory 以提高主机到设备的数据传输效率
    pin_memory = device.type in ("cuda", "mps")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


# 单个 epoch 的训练
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 清空梯度 -> 反传 -> 更新参数
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


# 验证/测试
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def save_checkpoint(model: nn.Module, path: str, epoch: int, model_type: str, best_acc: float):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "model_type": model_type,
            "best_acc": best_acc,
        },
        path,
    )


def save_history_csv(history: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(history.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        n = len(history[keys[0]])
        for i in range(n):
            w.writerow([history[k][i] for k in keys])


def plot_curves(history: dict, out_prefix: str):
    """
    保存两张图：
      - <prefix>_loss.png
      - <prefix>_acc.png
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[Warn] matplotlib 不可用，跳过画图：{e}")
        return

    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)

    # loss
    plt.figure()
    plt.plot(history["epoch"], history["train_loss"])
    plt.plot(history["epoch"], history["val_loss"])
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend(["train", "val"])
    plt.savefig(out_prefix + "_loss.png", dpi=200)
    plt.close()

    # acc
    plt.figure()
    plt.plot(history["epoch"], history["train_acc"])
    plt.plot(history["epoch"], history["val_acc"])
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.legend(["train", "val"])
    plt.savefig(out_prefix + "_acc.png", dpi=200)
    plt.close()


def confusion_matrix(model, loader, device, num_classes: int = 10):
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            for t, p in zip(y.view(-1), pred.view(-1)):
                cm[t.long(), p.long()] += 1
    return cm


def parse_args():
    parser = argparse.ArgumentParser(
        description="在 MNIST 上训练一个手写数字识别模型（DNN/CNN/LeNet 等，取决于 models.py 的注册表）"
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument(
        "--model-type",
        choices=sorted(MODEL_REGISTRY.keys()),
        default="cnn",
        help="选择模型结构（来自 models.py 的 MODEL_REGISTRY）",
    )
    parser.add_argument(
        "--save-path",
        default=None,
        help="模型保存路径，默认为 logs/mnist_<model>.pth",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="关闭轻量数据增强（RandomAffine），默认开启",
    )

    # 这两个参数是“升级版输出”用的（不传也行）
    parser.add_argument(
        "--log-dir",
        default="logs",
        help="训练日志与图片/CSV输出目录（默认 logs/）",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="不保存 loss/acc 曲线图（默认会保存）",
    )

    return parser.parse_args()


def main(args):
    seed_everything(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        augment=not args.no_augment,
        device=device,
    )

    model = build_model(args.model_type).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # 你原来就有 StepLR（保留）：每 5 个 epoch 把 lr 乘 0.5
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    os.makedirs(args.log_dir, exist_ok=True)

    save_path = args.save_path
    if save_path is None:
        save_path = os.path.join(args.log_dir, f"mnist_{args.model_type}.pth")

    best_acc = 0.0
    best_epoch = 0

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # 记录 history（用于 CSV + 曲线）
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        # 保存 best checkpoint
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            save_checkpoint(model, save_path, epoch, args.model_type, best_acc)

        print(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"lr={current_lr:.6f} best_acc={best_acc:.4f}"
        )

    # 保存 CSV + 曲线图
    csv_path = os.path.join(args.log_dir, f"mnist_{args.model_type}_history.csv")
    save_history_csv(history, csv_path)
    print(f"History saved to: {csv_path}")

    if not args.no_plot:
        plot_prefix = os.path.join(args.log_dir, f"mnist_{args.model_type}")
        plot_curves(history, plot_prefix)
        print(f"Plots saved to: {args.log_dir}/ (mnist_{args.model_type}_loss.png, _acc.png)")

    # 加载 best checkpoint，报告最终 test acc，并保存混淆矩阵
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    cm = confusion_matrix(model, test_loader, device)
    cm_path = os.path.join(args.log_dir, f"mnist_{args.model_type}_cm.txt")
    with open(cm_path, "w", encoding="utf-8") as f:
        f.write(str(cm.cpu().numpy()))

    print(
        f"\nBest accuracy {best_acc:.4f} at epoch {best_epoch}. "
        f"Checkpoint saved to: {save_path}"
    )
    print(f"Final test  loss={test_loss:.4f} acc={test_acc:.4f}")
    print(f"Confusion matrix saved to: {cm_path}")


if __name__ == "__main__":
    main(parse_args())
