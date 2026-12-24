"""Trains the example network and writes js/example.js.

    pip install torch scikit-learn safetensors
    python examples/digits.py

The data are the 8 x 8 test images of "Optical Recognition of Handwritten
Digits" (E. Alpaydin, C. Kaynak; UCI Machine Learning Repository, CC BY 4.0),
which come with scikit-learn.
"""
import base64
from pathlib import Path

import torch
from safetensors.torch import save
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(1)
pixels, labels = load_digits(return_X_y=True)
x, held_x, y, held_y = train_test_split(torch.tensor(pixels / 16).float(), torch.tensor(labels), test_size=0.25, random_state=1, stratify=labels)

model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU(), nn.Linear(24, 10))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.05)
for epoch in range(120):
    for batch in torch.randperm(len(x)).split(64):
        shift = x[batch] + 0.12 * torch.randn(len(batch), 64)
        loss = nn.functional.cross_entropy(model(shift), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

model.eval().half().float()
right = (model(held_x).argmax(1) == held_y).float().mean()
print(f"right on {right:.1%} of {len(held_x)} images it has not seen")

weights = save({name: t.half() for name, t in model.state_dict().items()}, metadata={"activation": "relu", "output": "softmax", "classes": ", ".join("0123456789")})
some = 240
images = bytes((held_x[:some] * 16).round().byte().flatten().tolist())
text = lambda raw: base64.b64encode(raw).decode()
Path(__file__).parent.parent.joinpath("js/example.js").write_text(
    "/* A digit recognizer and images it was not trained on. Made by examples/digits.py. */\n"
    f"self.Example = {{\n  weights: '{text(weights)}',\n  images: '{text(images)}',\n  labels: '{''.join(map(str, held_y[:some].tolist()))}',\n}};\n")
