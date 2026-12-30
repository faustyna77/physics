"""UpsilonNet: perceptron wielowarstwowy (MLP)."""
import torch
from torch import nn

ARCHITECTURES = {"MLP-1": (32,), "MLP-2": (64, 32), "MLP-3": (64, 32, 16), "MLP-4": (128, 64, 32, 16)}


class UpsilonNet(nn.Module):
    def __init__(self, n_features=3, hidden=(64, 32, 16), dropout=0.1):
        super().__init__()
        self.hidden = tuple(hidden)
        # standaryzacja jest częścią modelu, więc zapisuje się razem z wagami
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        layers, last = [], n_features
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
            last = h
        self.net = nn.Sequential(*layers, nn.Linear(last, 1))

    def forward(self, x):
        """Zwraca logit; sigmoid(logit) to wynik sieci w zakresie 0-1."""
        return self.net((x - self.mean) / self.std).squeeze(-1)

    def activations(self, x):
        """Wyjścia warstw ukrytych (po ReLU) zebrane przez register_forward_hook()."""
        out, hooks = [], []
        for m in self.net:
            if isinstance(m, nn.ReLU):
                hooks.append(m.register_forward_hook(lambda _m, _i, o: out.append(o.detach())))
        try:
            with torch.no_grad():
                logit = self(x)
        finally:
            for h in hooks:
                h.remove()
        return out, torch.sigmoid(logit)
