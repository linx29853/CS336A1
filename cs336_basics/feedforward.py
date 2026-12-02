import math

import torch
from torch import nn


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device=None, dtype=None):
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if d_ff is None:
            d_ff = math.ceil((8 * d_model / 3) / 64) * 64
        if d_ff <= 0:
            raise ValueError("d_ff must be positive")

        self.d_model = d_model
        self.d_ff = d_ff
        self.W_1 = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))
        self.W_2 = nn.Parameter(torch.empty(d_model, d_ff, device=device, dtype=dtype))
        self.W_3 = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))
        self._init_weights()

    def _init_weights(self):
        sigma = math.sqrt(2 / (self.d_model + self.d_ff))
        for weight in (self.W_1, self.W_2, self.W_3):
            nn.init.trunc_normal_(weight, mean=0, std=sigma, a=-3 * sigma, b=3 * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = silu(x @ self.W_1.T)
        content = x @ self.W_3.T
        hidden = gate * content
        return hidden @ self.W_2.T
