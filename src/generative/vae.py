"""Tabular beta-VAE for mixed numeric / categorical patient records.

Likelihood: Gaussian with a learned per-feature log-variance for numeric columns,
categorical cross-entropy for every one-hot block. Loss = recon + beta * KL.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TabularVAE(nn.Module):
    def __init__(self, dim, blocks, latent=4, hidden=64):
        super().__init__()
        self.blocks = blocks
        self.num_idx = [s for _, s, _, k in blocks if k == "num"]
        self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, dim))
        self.num_logsigma = nn.Parameter(torch.full((len(self.num_idx),), -0.5))
        self.latent = latent

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h).clamp(-8, 8)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(z), mu, lv

    def recon_loss(self, out, x):
        num_out, num_x = out[:, self.num_idx], x[:, self.num_idx]
        ls = self.num_logsigma
        nll = 0.5 * ((num_x - num_out) ** 2 / torch.exp(2 * ls)) + ls
        loss = nll.sum(1)
        for _, s, e, k in self.blocks:
            if k == "cat":
                loss = loss + F.cross_entropy(out[:, s:e], x[:, s:e].argmax(1), reduction="none")
        return loss.mean()

    @staticmethod
    def kl(mu, lv):
        return (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()

    @torch.no_grad()
    def sample(self, n, gen: torch.Generator):
        z = torch.randn(n, self.latent, generator=gen)
        return self.decode_sample(z, gen)

    @torch.no_grad()
    def decode_sample(self, z, gen: torch.Generator | None = None, stochastic=True):
        """Decode latent codes. Numeric: mean (+ learned noise); categorical: logits returned."""
        out = self.dec(z)
        if stochastic and gen is not None:
            noise = torch.randn(out.shape[0], len(self.num_idx), generator=gen) * torch.exp(self.num_logsigma)
            out[:, self.num_idx] = out[:, self.num_idx] + noise
        return out


def train_vae(X_train, X_val, blocks, beta=1.0, latent=4, hidden=64, epochs=400, lr=2e-3,
              batch_size=64, seed=0):
    torch.manual_seed(seed)
    model = TabularVAE(X_train.shape[1], blocks, latent, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, Xv = torch.tensor(X_train), torch.tensor(X_val)
    g = torch.Generator().manual_seed(seed)
    hist = {"train_recon": [], "train_kl": [], "val_recon": [], "val_kl": []}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        rs, ks = [], []
        for i in range(0, len(Xt), batch_size):
            xb = Xt[perm[i:i + batch_size]]
            out, mu, lv = model(xb)
            rec, kl = model.recon_loss(out, xb), model.kl(mu, lv)
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            rs.append(rec.item())
            ks.append(kl.item())
        if ep % 10 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                mu, lv = model.encode(Xv)
                outv = model.dec(mu)
                hist["val_recon"].append(model.recon_loss(outv, Xv).item())
                hist["val_kl"].append(model.kl(mu, lv).item())
            hist["train_recon"].append(float(np.mean(rs)))
            hist["train_kl"].append(float(np.mean(ks)))
    model.eval()
    return model, hist


@torch.no_grad()
def kl_per_dim(model, X):
    mu, lv = model.encode(torch.tensor(X))
    return (-0.5 * (1 + lv - mu ** 2 - lv.exp())).mean(0).numpy()
