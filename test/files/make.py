"""Writes the files that test/weights.test.js reads, with PyTorch, scikit-learn
and safetensors themselves, and what those libraries answer for them.

    pip install torch scikit-learn safetensors
    python test/files/make.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file as save_numpy
from safetensors.torch import save_file
from sklearn.datasets import load_iris
from sklearn.neural_network import MLPClassifier
from torch import nn

torch.manual_seed(3)
here = Path(__file__).parent
answers = {}


class Net(nn.Module):
    """Its layers sort differently by name than by use."""

    def __init__(self):
        super().__init__()
        self.stem, self.body, self.head, self.act = nn.Linear(5, 9), nn.Linear(9, 9), nn.Linear(9, 3), nn.Tanh()

    def forward(self, x):
        return self.head(self.act(self.body(self.act(self.stem(x)))))


def note(names, model, act="tanh", out="softmax", inputs=5):
    x = torch.randn(4, inputs)
    y = model(x).softmax(-1) if out == "softmax" else model(x)
    for name in names:
        answers[name] = {"act": act, "out": out, "x": x.tolist(), "y": y.tolist()}


net = Net()
state = net.state_dict()
torch.save(state, here / "state.pt")
torch.save({"epoch": 3, "model": state, "optimizer": torch.optim.Adam(net.parameters()).state_dict()}, here / "checkpoint.pth")
torch.save(net, here / "whole.pt")
torch.save(state, here / "old.pt", _use_new_zipfile_serialization=False)
note(["state.pt", "checkpoint.pth", "whole.pt", "old.pt"], net)

deep = nn.Sequential(*[m for n, k in [(5, 7), (7, 7), (7, 7), (7, 7), (7, 7)] for m in (nn.Linear(n, k), nn.GELU())], nn.Linear(7, 2))
save_file(deep.state_dict(), here / "deep.safetensors", metadata={"activation": "gelu", "output": "softmax", "classes": "no, yes"})
note(["deep.safetensors"], deep, "gelu")
half = nn.Sequential(nn.Linear(5, 6), nn.SiLU(), nn.Linear(6, 2)).half().float()
save_file({k: v.half() for k, v in half.state_dict().items()}, here / "half.safetensors")
note(["half.safetensors"], half, "silu", "linear")

x, y = load_iris(return_X_y=True)
clf = MLPClassifier((10, 8), max_iter=800, random_state=1).fit(x, y)
arrays = [a for pair in zip(clf.coefs_, clf.intercepts_) for a in pair]
save_numpy({f"{i}.{k}": a for i, pair in enumerate(zip(clf.coefs_, clf.intercepts_)) for k, a in zip(("kernel", "bias"), pair)}, here / "sklearn.safetensors")
np.savez_compressed(here / "sklearn.npz", *arrays)
(here / "sklearn.json").write_text(json.dumps([a.tolist() for a in arrays]))
for name in ("sklearn.safetensors", "sklearn.npz", "sklearn.json"):
    answers[name] = {"act": "relu", "out": "softmax", "x": x[::40].tolist(), "y": clf.predict_proba(x[::40]).tolist()}

norm = nn.ModuleDict({"bn": nn.BatchNorm1d(8), "fc1": nn.Linear(4, 8), "fc2": nn.Linear(8, 2)})
save_file(norm.state_dict(), here / "norm.safetensors")
save_file(nn.TransformerEncoderLayer(8, 2, 12).state_dict(), here / "attention.safetensors")
save_file(nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(16, 6), nn.ReLU(), nn.Linear(6, 2)).state_dict(), here / "conv.safetensors")
(here / "answers.json").write_text(json.dumps(answers))
