import argparse
import os

import torch
from torchvision import transforms
from PIL import Image, ImageOps

from models import MODEL_REGISTRY, build_model, get_device

NORMALIZE = transforms.Normalize((0.1307,), (0.3081,))


def center_and_resize(img: Image.Image) -> Image.Image:
    """裁剪非空区域并保持比例缩放到正方形，以贴近 MNIST 居中风格。"""
    bbox = img.getbbox()
    if bbox is None:
        raise ValueError("图片内容为空，无法预测")

    digit = img.crop(bbox)
    side = max(digit.size)
    canvas = Image.new("L", (side, side), color=0)
    offset = ((side - digit.size[0]) // 2, (side - digit.size[1]) // 2)
    canvas.paste(digit, offset)
    return canvas.resize((28, 28))


def preprocess_image(img_path, invert=True):
    """
    读入图片 -> 灰度 -> (可选)反色 -> 裁剪/居中 -> 28x28 -> 标准化张量

    invert=True 适合【白底黑字】的图片；MNIST 是黑底白字，所以默认反色。
    """
    img = Image.open(img_path).convert("L")
    if invert:
        img = ImageOps.invert(img)

    img_28 = center_and_resize(img)
    tensor = transforms.Compose([transforms.ToTensor(), NORMALIZE])(img_28)
    return tensor, img_28


def load_model(model_type, weights_path, device):
    checkpoint = torch.load(weights_path, map_location=device)

    ckpt_model_type = (
        checkpoint.get("model_type") if isinstance(checkpoint, dict) else model_type
    )
    state_dict = checkpoint.get("model_state") if isinstance(checkpoint, dict) else checkpoint

    model = build_model(ckpt_model_type).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt_model_type


def predict_single_image(weights_path, model_type, img_path, invert=True):
    device = get_device()
    print("Using device:", device)

    model, ckpt_model_type = load_model(model_type, weights_path, device)
    if ckpt_model_type != model_type:
        print(f"权重文件标记的模型类型为 {ckpt_model_type} ，已自动切换。")

    tensor, img_for_show = preprocess_image(img_path, invert=invert)
    tensor = tensor.unsqueeze(0).to(device)  # [1, 1, 28, 28]

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred = probs.argmax(dim=1).item()
        prob_value = probs[0, pred].item()

    print(f"\n图片：{img_path}")
    print(f"预测结果：{pred} ，置信度：{prob_value:.4f}")
    print("各类别概率：", probs.cpu().numpy().round(4))

    os.makedirs("debug", exist_ok=True)
    base_name = os.path.basename(img_path)
    save_path = os.path.join("debug", f"processed_{base_name}_28x28.png")
    img_for_show.save(save_path)
    print(f"预处理后的 28x28 灰度图已保存到：{save_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用训练好的模型对单张手写数字图片进行预测"
    )
    parser.add_argument("image", help="要预测的图片路径，例如 images/1.png")
    parser.add_argument(
        "--model-type",
        choices=sorted(MODEL_REGISTRY.keys()),
        default="cnn",
        help="选择模型结构，需与权重匹配",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="模型权重路径，默认为 logs/mnist_<model-type>.pth",
    )
    parser.add_argument(
        "--no-invert",
        action="store_true",
        help="如果图片本身是黑底白字，请加上该参数，不做反色处理",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    invert_flag = not args.no_invert
    weights = args.weights or os.path.join("logs", f"mnist_{args.model_type}.pth")

    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"找不到模型权重 {weights} ，请先运行 dnn_mnist.py 训练并保存模型。"
        )
    if not os.path.exists(args.image):
        raise FileNotFoundError(f"找不到测试图片 {args.image} ，请检查路径。")

    predict_single_image(weights, args.model_type, args.image, invert=invert_flag)
