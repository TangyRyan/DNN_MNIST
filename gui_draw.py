import argparse
import os
import tkinter as tk
from tkinter import messagebox
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

# --- 兼容性处理：如果没有 models 文件也能运行 UI ---
try:
    from models import MODEL_REGISTRY, build_model, get_device
except ImportError:
    MODEL_REGISTRY = {"cnn": "CNN"}


    def get_device():
        return "cpu"


    def build_model(t):
        return torch.nn.Identity()

NORMALIZE = transforms.Normalize((0.1307,), (0.3081,))


class MinimalApp:
    def __init__(self, root, model_type="cnn", model_path=None):
        self.root = root
        self.root.title("手写数字识别")
        self.root.configure(bg="#fafafa")  # 极简灰白底色
        self.root.geometry("360x600")  # 手机屏幕比例
        self.root.resizable(False, False)

        # 视觉配置
        self.brush_width = 18
        self.canvas_size = 280
        self.colors = {
            "bg": "#fafafa",
            "card": "#ffffff",
            "text": "#1f2937",
            "subtext": "#6b7280",
            "accent": "#6366f1",  # 靛蓝色
            "bar_bg": "#e5e7eb",
        }

        # 数据初始化
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.transform = transforms.Compose([transforms.ToTensor(), NORMALIZE])
        self.last_x, self.last_y = None, None

        # 模型加载
        self.device = get_device()
        self.model_path = model_path or os.path.join("logs", f"mnist_{model_type}.pth")
        self.model = self._safe_load_model(model_type)

        self._build_ui()
        self._bind_events()

    def _safe_load_model(self, model_type):
        """安全加载模型，失败则返回 Mock"""
        if os.path.exists(self.model_path):
            try:
                ckpt = torch.load(self.model_path, map_location=self.device)
                m_type = ckpt.get("model_type", model_type) if isinstance(ckpt, dict) else model_type
                state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
                model = build_model(m_type).to(self.device)
                model.load_state_dict(state)
                model.eval()
                return model
            except Exception as e:
                print(f"Error loading: {e}")

        # Mock 模型（用于演示）
        class Mock(torch.nn.Module):
            def forward(self, x): return torch.randn(1, 10)

        return Mock()

    def _build_ui(self):
        # 1. 顶部标题区
        header = tk.Frame(self.root, bg=self.colors["bg"], pady=20)
        header.pack(fill=tk.X)
        tk.Label(header, text="手写数字识别", font=("Helvetica", 16, "bold"),
                 bg=self.colors["bg"], fg=self.colors["text"]).pack()
        tk.Label(header, text="DNN/CNN", font=("Helvetica", 10),
                 bg=self.colors["bg"], fg=self.colors["subtext"]).pack(pady=(4, 0))

        # 2. 核心绘画卡片（带阴影感的边框）
        card = tk.Frame(self.root, bg=self.colors["card"], padx=10, pady=10,
                        highlightthickness=1, highlightbackground="#e5e7eb")
        card.pack(pady=10)

        # 为了识别准确，画布依然是黑底，但外框是白的
        self.canvas = tk.Canvas(card, width=self.canvas_size, height=self.canvas_size,
                                bg="black", bd=0, highlightthickness=0, cursor="dot")
        self.canvas.pack()

        # 3. 结果展示区 (动态列表)
        self.res_frame = tk.Frame(self.root, bg=self.colors["bg"], padx=40)
        self.res_frame.pack(fill=tk.BOTH, expand=True, pady=20)

        # 结果标签列表 (Top 1, 2, 3)
        self.res_labels = []
        for i in range(3):
            # 每一行是一个 Frame：左边是数字，中间是进度条，右边是百分比
            row = tk.Frame(self.res_frame, bg=self.colors["bg"], pady=4)
            row.pack(fill=tk.X)

            lbl_digit = tk.Label(row, text="-", font=("Helvetica", 14, "bold"),
                                 width=2, anchor="w", bg=self.colors["bg"], fg=self.colors["text"])
            lbl_digit.pack(side=tk.LEFT)

            # 进度条画布
            bar_can = tk.Canvas(row, height=8, bg=self.colors["bar_bg"], highlightthickness=0)
            bar_can.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)

            lbl_conf = tk.Label(row, text="0%", font=("Helvetica", 10),
                                width=5, anchor="e", bg=self.colors["bg"], fg=self.colors["subtext"])
            lbl_conf.pack(side=tk.RIGHT)

            self.res_labels.append({"digit": lbl_digit, "bar": bar_can, "conf": lbl_conf, "rect": None})

        # 4. 底部清空按钮
        btn = tk.Button(self.root, text="清空画布", command=self.clear,
                        bg="white", fg="#ef4444", relief=tk.FLAT,
                        font=("Helvetica", 11), activebackground="#fee2e2",
                        bd=0, highlightthickness=1, highlightbackground="#ef4444")
        btn.pack(side=tk.BOTTOM, pady=30, ipadx=20, ipady=5)

    def _bind_events(self):
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_paint)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)  # 关键：抬起鼠标时预测
        self.root.bind("<Key-c>", lambda e: self.clear())

    def on_press(self, event):
        self.last_x, self.last_y = event.x, event.y

    def on_paint(self, event):
        if self.last_x:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                    fill="white", width=self.brush_width, capstyle=tk.ROUND, smooth=True)
            self.draw.line([self.last_x, self.last_y, event.x, event.y], fill=255, width=self.brush_width,
                           joint="curve")
            self.last_x, self.last_y = event.x, event.y

    def on_release(self, event):
        self.last_x, self.last_y = None, None
        self.predict()  # 自动触发预测

    def predict(self):
        bbox = self.image.getbbox()
        if not bbox: return

        # 智能裁剪与缩放
        digit = self.image.crop(bbox)
        size = max(digit.size)
        new_img = Image.new("L", (int(size * 1.4), int(size * 1.4)), 0)
        new_img.paste(digit, ((new_img.width - digit.width) // 2, (new_img.height - digit.height) // 2))
        img_tensor = self.transform(new_img.resize((28, 28))).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(img_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        # 获取前三名：argsort 返回索引，[-3:] 取最后三个，[::-1] 倒序变成 第一、第二、第三
        top3_indices = probs.argsort()[-3:][::-1]

        # 更新 UI
        for i, idx in enumerate(top3_indices):
            p = probs[idx]
            ui = self.res_labels[i]

            # 颜色逻辑：第一名是强调色，其他是灰色
            color = self.colors["accent"] if i == 0 else "#9ca3af"

            ui["digit"].config(text=str(idx), fg=color)
            ui["conf"].config(text=f"{p:.0%}")

            # 绘制/更新进度条
            ui["bar"].delete("all")
            # 动态计算长度
            w = ui["bar"].winfo_width()
            if w < 10: w = 150  # 初始默认值
            ui["bar"].create_rectangle(0, 0, w * p, 8, fill=color, width=0)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)
        for ui in self.res_labels:
            ui["digit"].config(text="-")
            ui["conf"].config(text="0%")
            ui["bar"].delete("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", default="cnn")
    args, _ = parser.parse_known_args()

    root = tk.Tk()
    app = MinimalApp(root, model_type=args.model_type)
    root.mainloop()