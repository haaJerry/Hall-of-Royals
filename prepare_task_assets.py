import os
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn


class TinyClassClassifier(nn.Module):
    """Small CNN for 4 synthetic visual classes:
    0: horizontal_stripes
    1: vertical_bars
    2: bright_circle
    3: diagonal_grid
    """
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def make_synthetic_image(class_idx: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (64, 64), color=(30, 30, 35))
    draw = ImageDraw.Draw(img)

    if class_idx == 0:
        for y in range(2, 64, 4):
            draw.line([(0, y), (63, y)], fill=(235, 235, 240), width=1)
    elif class_idx == 1:
        for x in range(0, 64, 16):
            draw.rectangle([x, 0, x + 7, 63], fill=(70, 180, 245))
    elif class_idx == 2:
        draw.ellipse([12, 12, 52, 52], fill=(245, 190, 50))
    elif class_idx == 3:
        for offset in range(-64, 128, 6):
            draw.line([(0, offset), (63, offset + 63)], fill=(120, 230, 140), width=1)

    noise = rng.integers(-8, 9, size=(64, 64, 3), dtype=np.int16)
    arr = np.clip(np.asarray(img, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def train_and_export(out_dir: str = "task_assets"):
    os.makedirs(out_dir, exist_ok=True)
    val_dir = os.path.join(out_dir, "val_dataset")
    os.makedirs(val_dir, exist_ok=True)

    torch.manual_seed(42)
    model = TinyClassClassifier(num_classes=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    model.train()
    for step in range(400):
        labels = torch.randint(0, 4, (32,))
        imgs = []
        for idx, lbl in enumerate(labels.tolist()):
            im = make_synthetic_image(lbl, seed=1000 + step * 32 + idx)
            t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
            imgs.append(t)
        batch = (torch.stack(imgs) - mean) / std
        optimizer.zero_grad()
        loss = criterion(model(batch), labels)
        loss.backward()
        optimizer.step()

    model.eval()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_size": (64, 64),
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "classes": ["horizontal_stripes", "vertical_bars", "bright_circle", "diagonal_grid"],
        },
        os.path.join(out_dir, "checkpoint.pt"),
    )

    dummy_input = torch.randn(1, 3, 64, 64)
    onnx_path = os.path.join(out_dir, "classifier.onnx")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    manifest_lines = ["filename,label"]
    for c in range(4):
        for i in range(20):
            fname = f"img_{c}_{i:02d}.png"
            im = make_synthetic_image(c, seed=9000 + c * 100 + i)
            im.save(os.path.join(val_dir, fname))
            manifest_lines.append(f"{fname},{c}")

    with open(os.path.join(val_dir, "labels.csv"), "w") as f:
        f.write("\n".join(manifest_lines))

    print(f"Generated assets in ./{out_dir}")


if __name__ == "__main__":
    train_and_export()