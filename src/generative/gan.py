"""Tabular WGAN-GP (Gulrajani et al., 2017) with Gumbel-softmax categorical heads.

Generator: noise -> MLP -> [numeric (linear) | one softmax block per categorical].
Critic   : MLP without batch-norm (required for the gradient penalty).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Generator(nn.Module):
    def __init__(self, noise_dim, dim, blocks, hidden=128):
        super().__init__()
        self.blocks = blocks
        self.net = nn.Sequential(nn.Linear(noise_dim, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, dim))
        self.noise_dim = noise_dim

    def forward(self, z, tau=0.2, hard=False):
        raw = self.net(z)
        parts = []
        for _, s, e, k in self.blocks:
            if k == "num":
                parts.append(raw[:, s:e])
            else:
                parts.append(F.gumbel_softmax(raw[:, s:e], tau=tau, hard=hard))
        return torch.cat(parts, 1)


class Critic(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)


def gradient_penalty(critic, real, fake):
    a = torch.rand(real.size(0), 1)
    xi = (a * real + (1 - a) * fake).requires_grad_(True)
    grad = torch.autograd.grad(critic(xi).sum(), xi, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


def train_wgan_gp(X_train, blocks, noise_dim=16, epochs=600, lr=2e-4, n_critic=5, gp_lambda=10.0,
                  batch_size=64, seed=0, monitor=None, monitor_every=50):
    """`monitor(G)` -> dict is called every `monitor_every` epochs (e.g. fidelity on val data)."""
    torch.manual_seed(seed)
    dim = X_train.shape[1]
    G, D = Generator(noise_dim, dim, blocks), Critic(dim)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.9))
    Xt = torch.tensor(X_train)
    g = torch.Generator().manual_seed(seed)
    hist = {"epoch": [], "critic_loss": [], "w_distance": [], "gp": [], "g_loss": [], "monitor": []}
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        cl, wd, gps, gl = [], [], [], []
        for i in range(0, len(Xt), batch_size):
            real = Xt[perm[i:i + batch_size]]
            fake = G(torch.randn(len(real), noise_dim)).detach()
            gp = gradient_penalty(D, real, fake)
            w = D(real).mean() - D(fake).mean()
            loss_d = -w + gp_lambda * gp
            optD.zero_grad()
            loss_d.backward()
            optD.step()
            cl.append(loss_d.item())
            wd.append(w.item())
            gps.append(gp.item())
            step += 1
            if step % n_critic == 0:
                loss_g = -D(G(torch.randn(batch_size, noise_dim))).mean()
                optG.zero_grad()
                loss_g.backward()
                optG.step()
                gl.append(loss_g.item())
        hist["epoch"].append(ep)
        hist["critic_loss"].append(float(np.mean(cl)))
        hist["w_distance"].append(float(np.mean(wd)))
        hist["gp"].append(float(np.mean(gps)))
        hist["g_loss"].append(float(np.mean(gl)) if gl else float("nan"))
        if monitor is not None and (ep % monitor_every == 0 or ep == epochs - 1):
            G.eval()
            hist["monitor"].append({"epoch": ep, **monitor(G)})
            G.train()
    G.eval()
    return G, hist


@torch.no_grad()
def gan_sample(G, n, seed):
    torch.manual_seed(seed)
    return G(torch.randn(n, G.noise_dim), hard=True).numpy()
