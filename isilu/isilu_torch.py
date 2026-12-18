"""isilu_torch.py — troca as SiLU de uma rede PyTorch pela aproximação i-SiLU.

Nível (a) da Y1: a curva aproximada em ponto flutuante, sem quantização.
    i-SiLU(x) = x * (1 + L(x)) / 2
    L(x)      = sign(x) * (alpha * (min(|x|, c) - c)^2 + 1)

Uso:
    from isilu_torch import troca_silu
    n = troca_silu(modelo)        # devolve quantas SiLU foram trocadas
"""

import torch
import torch.nn as nn


class ISiLU(nn.Module):
    def __init__(self, c=4.93, alpha=-0.0310):
        super().__init__()
        self.c, self.alpha = c, alpha

    def forward(self, x):
        L = torch.sign(x) * (self.alpha * (torch.clamp(x.abs(), max=self.c) - self.c) ** 2 + 1)
        return x * (1 + L) / 2

    def extra_repr(self):
        return f"c={self.c}, alpha={self.alpha}"


def troca_silu(modelo, c=4.93, alpha=-0.0310):
    """Percorre a rede e troca cada nn.SiLU por ISiLU. Devolve quantas trocou."""
    n = 0
    for nome, filho in modelo.named_children():
        if isinstance(filho, nn.SiLU):
            setattr(modelo, nome, ISiLU(c, alpha))
            n += 1
        else:
            n += troca_silu(filho, c, alpha)
    return n
