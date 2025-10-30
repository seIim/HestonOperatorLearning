import torch
import torch.nn as nn
import math

class MLP(nn.Module):
    def __init__(self, in_dim=3, width=128, depth=3, out_dim=256):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(dim, width))
            layers.append(nn.GELU())
            dim = width
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=math.sqrt(2))
            nn.init.zeros_(m.bias)
    def forward(self, x):
        return self.net(x)


class DeepONet(nn.Module):
    def __init__(self, branch_in=6, trunk_in=3, latent_dim=256):
        super().__init__()
        self.branch = MLP(in_dim=branch_in,
                          width=latent_dim, depth=4,
                          out_dim=latent_dim)
        self.trunk  = MLP(in_dim=trunk_in,
                          width=latent_dim, depth=4,
                          out_dim=latent_dim)
    def forward(self, mu, x):
        b = self.branch(mu)
        t = self.trunk(x)
        return nn.Softplus()(torch.sum(b * t, dim=-1, keepdim=True))