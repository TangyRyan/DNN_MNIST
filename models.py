import torch
from torch import nn


def get_device():
    """
    优先使用 CUDA，其次 MPS，最后退回 CPU。
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


class DNN(nn.Module):
    """简单的全连接网络（MLP / DNN）"""

    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    """
    现代风格小型 CNN（含 BN/Dropout），用于对比 DNN 与 CNN
    输入：1x28x28
    """

    def __init__(self, dropout1: float = 0.25, dropout2: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 28x28
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 28x28
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 14x14
            nn.Dropout(dropout1),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 14x14
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 7x7
            nn.Dropout(dropout1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout2),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class LeNet(nn.Module):
    """
    LeNet 风格 CNN（适配 MNIST 28x28）
    结构：Conv(5x5)->Pool->Conv(5x5)->Pool->FC->FC->FC
    """

    def __init__(self, activation: str = "relu", pool: str = "avg"):
        super().__init__()

        activation = activation.lower()
        pool = pool.lower()

        if activation == "tanh":
            Act = nn.Tanh
        elif activation == "relu":
            Act = nn.ReLU
        else:
            raise ValueError("activation 必须是 'relu' 或 'tanh'")

        if pool == "avg":
            Pool = nn.AvgPool2d
        elif pool == "max":
            Pool = nn.MaxPool2d
        else:
            raise ValueError("pool 必须是 'avg' 或 'max'")

        # 28x28 -> conv5(valid) -> 24x24 -> pool2 -> 12x12
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=0)
        self.act1 = Act()
        self.pool1 = Pool(kernel_size=2, stride=2)

        # 12x12 -> conv5(valid) -> 8x8 -> pool2 -> 4x4
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, padding=0)
        self.act2 = Act()
        self.pool2 = Pool(kernel_size=2, stride=2)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            Act(),
            nn.Linear(120, 84),
            Act(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        return self.classifier(x)


class ResNet18MNIST(nn.Module):
    """
    ResNet-18 for MNIST:
    - conv1: 3x3, stride=1, padding=1, in_channels=1
    - remove maxpool
    - fc -> 10 classes
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        from torchvision import models  # 放这里避免你环境没装 torchvision 时导入就炸

        m = models.resnet18(weights=None)

        # 改第一层：适配 1 通道 + 小图
        m.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()

        # 改分类头
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)

        self.model = m

    def forward(self, x):
        return self.model(x)


MODEL_REGISTRY = {
    "dnn": DNN,
    "cnn": SimpleCNN,
    "lenet": LeNet,

    # 近年模型对比（方案B）
    "resnet18": ResNet18MNIST,
}


def build_model(name: str = "cnn") -> nn.Module:
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"未知模型 {name} ，可选项：{', '.join(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key]()