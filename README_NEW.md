# DNN MNIST（CUDA/MPS/CPU 自适应）

这个版本的 README 概览项目用法、依赖与设备选择策略（已支持 Apple MPS）。

## 特性
- 支持多模型：`dnn`、`cnn`、`lenet`，通过 `--model-type` 选择。
- 数据增强：训练集可选 `RandomAffine` 轻量扰动（默认开启）。
- 学习率调度：`StepLR` 每 5 epoch 衰减 0.5。
- 最优权重自动保存，附带训练曲线（可选）和混淆矩阵。
- 设备自动选择：CUDA 优先，其次 MPS，最后 CPU。

## 环境依赖
- Python 3.8+（已测试）
- PyTorch + torchvision（安装时可选择 CUDA 版；在 Apple 芯片需 >=1.12 支持 MPS）
- 可选：`matplotlib` 用于保存 loss/acc 曲线

## 快速开始
```bash
# 训练（默认使用 CNN，15 epoch，batch=128）
python dnn_mnist.py

# 切换模型
python dnn_mnist.py --model-type dnn      # 全连接基线
python dnn_mnist.py --model-type lenet    # LeNet 风格

# 关闭数据增强
python dnn_mnist.py --no-augment

# 调整超参
python dnn_mnist.py --epochs 10 --batch-size 256 --lr 5e-4
```

## 设备与性能
- 设备选择逻辑：CUDA > MPS > CPU（见 `models.py:get_device()`）。
- Apple M 系列上，MPS 通常比 CPU 快 1.5~3 倍（视批量与 I/O 而定），但仍弱于高端 NVIDIA CUDA。
- 数据加载已针对 CUDA/MPS 打开 `pin_memory`，中等 batch (128~512) 下更稳定。
- 如需强制回退 CPU，可在代码里手动改 `device`，或设置 `PYTORCH_ENABLE_MPS_FALLBACK=1` 并屏蔽可用设备判断。

## 推理/演示
- 单张图片预测：`python predict_image.py --image path/to/img.png --model logs/mnist_cnn.pth`
  - 会自动做灰度、缩放到 28×28、（可选）反色，对齐 MNIST 风格。
- 手写画板 GUI：`python gui_draw.py`，在弹出的画布上书写后点击预测。

## 输出与日志
- 权重：`logs/mnist_<model>.pth`（验证准确率最高的 checkpoint）
- 训练记录：`logs/mnist_<model>_history.csv`
- 曲线：`logs/mnist_<model>_loss.png`、`logs/mnist_<model>_acc.png`（若未加 `--no-plot`）
- 混淆矩阵：`logs/mnist_<model>_cm.txt`

## 其他提示
- 随机性：默认 `--seed 42`，可修改以重新抽样初始权重。
- 数据：`torchvision.datasets.MNIST` 自动下载到 `./data`，若网络受限可提前手动放置。
- 如果推理出现“全预测成同一类”，检查是否与训练预处理一致（灰度、大小、反色、标准化）。 
