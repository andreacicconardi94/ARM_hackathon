#!/usr/bin/env python
"""
vae.py - Variational autoencoder + Gaussian mixture for segmenting 4D-STEM data,
with per-pixel uncertainty maps. Works on the output folder of preprocess.py.

Pipeline
  1. Load X (N, 64, 64), coords, mask, meta from a preprocess.py output folder.
  2. Input scaling (default): mean pattern subtracted, divided by one global std.
     Train a VAE. The reconstruction loss uses ONLY the valid detector pixels (mask).
     Observation noise is a learned scalar (Gaussian likelihood), so reconstruction and
     KL balance themselves; beta is linearly annealed from 0 to its final value
     ("KL annealing") to avoid posterior collapse.
     Two decoders:
       --decoder conv  convolutional decoder (default)
       --decoder nmf   x_hat = sum_k w_k(z) * h_k with w_k >= 0 and h_k >= 0:
                       K non-negative basis patterns, readable like NMF components
                       (optionally initialised from NMF components: --nmf-init file.npy).
                       Outputs per pixel: weights, fractions f_k = w_k / sum w over the
                       non-background components (--background), their std over latent draws,
                       impurity = 1 - max f, dominant component.
  3. Encode every pattern: mu (position in the latent space), sigma (encoder uncertainty),
     reconstruction error.
  4. Gaussian mixture on mu: K fixed (--k) or chosen by BIC over a range (--k-range).
     --gmm global   (default) one GMM fitted on the training patterns, applied to all patterns
     --gmm per-area one GMM per dataset: the encoder is shared, the grouping is redone on each
                    sample. Use it for samples not seen in training (see generalisation.py).
     --gmm pretrained  the GMM saved next to --model (gmm.pkl)
     Responsibilities gamma_k = p(cluster k | z), labels = argmax, entropy
     H = -sum_k gamma_k log gamma_k (normalised by log K: 0 = certain, 1 = maximally unsure).
  5. Optional spatial clean-up of the labels (3x3 majority filter).
  6. Everything is saved on the scan grid (ny, nx) in the team format:
       labels.npy (int, -1 where no data), labels_smooth.npy, probs.npy (ny, nx, K),
       z_mu.npy / z_sigma.npy (ny, nx, d), entropy.npy, recon_error.npy,
       cluster_mean_patterns.npy (K, 64, 64), model.pt, gmm.pkl, results.json, figures *.png
  7. --model path/model.pt applies a trained model to new data without training: architecture,
     input mask and scaling come from the checkpoint; detector pixels the model expects but the new
     data lack are filled with the model's mean pattern.

Usage
  python vae.py --data prep_1a --out vae_1a
  python vae.py --data prep_1a --out vae_1a_k8 --k 8 --latent 8 --beta 1 --epochs 40
  python vae.py --data prep_1a --out vae_nmf --decoder nmf --n-basis 8 --nmf-init nmf_components.npy
  python vae.py --data prep_spots --out vae_nmf --decoder nmf --n-basis 6 --nmf-init auto
  python vae.py --data prep_1a --out vae_1a --reuse-model     (skip training, redo GMM/maps)
  python vae.py --data "Data 1a" "Data 1b" "Data 1c" --out vae_abc               (joint training)
  python vae.py --data "Data 1a" "Data 1b" "Data 1c" --train-on "Data 1a,Data 1b" --out vae_loo_c
                                                       (leave-one-area-out: 1c only encoded)
  python vae.py --data "Data new" --model vae_abc/model.pt --gmm per-area --k 8 --out vae_new
                                                       (new sample: trained encoder, its own GMM)
  With several datasets the outputs of each one go in <out>/<dataset folder name>/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch is needed: pip install torch")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_preprocessed, to_map  # noqa: E402


# ============================================================================ model
class Encoder(nn.Module):
    """64x64 -> 32 -> 16 -> 8 -> dense -> (mu, logvar)."""

    def __init__(self, d, ch=(16, 32, 64), hw=64):
        super().__init__()
        layers, c_in = [], 1
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 4, 2, 1), nn.BatchNorm2d(c), nn.LeakyReLU(0.1)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        s = hw // 2 ** len(ch)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c_in * s * s, 128), nn.LeakyReLU(0.1))
        self.mu = nn.Linear(128, d)
        self.logvar = nn.Linear(128, d)

    def forward(self, x):
        h = self.fc(self.conv(x))
        return self.mu(h), self.logvar(h).clamp(-12, 6)


class ConvDecoder(nn.Module):
    def __init__(self, d, ch=(64, 32, 16), hw=64):
        super().__init__()
        self.s, self.c0 = hw // 2 ** len(ch), ch[0]
        self.fc = nn.Sequential(nn.Linear(d, 128), nn.LeakyReLU(0.1),
                                nn.Linear(128, ch[0] * self.s * self.s), nn.LeakyReLU(0.1))
        layers = []
        for c_in, c_out in zip(ch, list(ch[1:]) + [16]):
            layers += [nn.ConvTranspose2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.1)]
        layers += [nn.Conv2d(16, 1, 3, 1, 1)]    # linear output: the data are centred (see --scale)
        self.deconv = nn.Sequential(*layers)

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, self.c0, self.s, self.s))


class NMFDecoder(nn.Module):
    """x_hat = sum_k w_k(z) h_k ; w_k = softplus(MLP(z)) >= 0 ; h_k >= 0.
    Each basis pattern h_k is normalised to mean 1 over the valid detector pixels, so that
    w_k is directly "how much of the mean intensity comes from basis k" and the fractions
    w_k / sum_j w_j are comparable between components (no scale exchange between w and h)."""

    def __init__(self, d, n_basis, hw=64, init=None, mask=None):
        super().__init__()
        self.hw = hw
        m = np.ones((hw, hw), np.float32) if mask is None else mask.astype(np.float32)
        self.register_buffer("m", torch.tensor(m.reshape(1, -1)))
        self.w = nn.Sequential(nn.Linear(d, 128), nn.LeakyReLU(0.1), nn.Linear(128, n_basis))
        if init is not None:
            h0 = np.nan_to_num(np.asarray(init, np.float64).reshape(n_basis, hw * hw), nan=0.0)
            h0 = h0 / np.maximum((h0 * m.reshape(1, -1)).sum(1, keepdims=True) / m.sum(), 1e-12)
            h0 = np.log(np.expm1(np.clip(h0, 1e-3, None)))          # inverse softplus
            self.H = nn.Parameter(torch.tensor(h0, dtype=torch.float32))
        else:
            self.H = nn.Parameter(torch.randn(n_basis, hw * hw) * 0.1)

    def _h(self):
        h = F.softplus(self.H) * self.m
        return h / (h.sum(1, keepdim=True) / self.m.sum()).clamp_min(1e-12)

    def basis(self):
        return self._h().view(-1, self.hw, self.hw)

    def weights(self, z):
        return F.softplus(self.w(z))

    def forward(self, z):
        return (self.weights(z) @ self._h()).view(-1, 1, self.hw, self.hw)


class VAE(nn.Module):
    def __init__(self, d, decoder="conv", n_basis=8, hw=64, nmf_init=None, mask=None):
        super().__init__()
        self.enc = Encoder(d, hw=hw)
        self.dec = ConvDecoder(d, hw=hw) if decoder == "conv" else NMFDecoder(d, n_basis, hw, nmf_init, mask)
        self.log_noise = nn.Parameter(torch.tensor(np.log(0.05), dtype=torch.float32))  # log sigma_n^2

    def forward(self, x):
        mu, logvar = self.enc(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)   # reparameterisation trick
        return self.dec(z), mu, logvar


def vae_loss(xhat, x, mu, logvar, mask, log_noise, beta):
    """Per-pattern negative ELBO, averaged over the batch.
    rec = 0.5 * sum_valid [(x - xhat)^2 / s^2 + log s^2]   (Gaussian likelihood, learned s^2)
    kl  = 0.5 * sum_j (mu_j^2 + sigma_j^2 - log sigma_j^2 - 1)"""
    m = mask.view(1, 1, *mask.shape)
    se = ((x - xhat) ** 2 * m).sum((1, 2, 3))
    n_valid = m.sum()
    rec = 0.5 * (se * torch.exp(-log_noise) + n_valid * log_noise)
    kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1)
    return (rec + beta * kl).mean(), rec.mean(), kl.mean(), (se / n_valid).mean()


# ============================================================================ training
def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(model, X, mask, cfg, dev, log):
    N = len(X)
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(N)
    n_val = max(1, int(cfg["val_frac"] * N))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    Xt = torch.from_numpy(np.ascontiguousarray(X)).unsqueeze(1)        # (N,1,64,64) CPU
    mk = torch.from_numpy(mask.astype(np.float32)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    hist = []
    bs = cfg["batch"]
    for ep in range(cfg["epochs"]):
        beta = cfg["beta"] * min(1.0, (ep + 1) / max(1, cfg["warmup"]))   # KL annealing
        model.train()
        t0 = time.time()
        order = rng.permutation(tr_idx)
        acc = np.zeros(4)
        for i in range(0, len(order), bs):
            xb = Xt[order[i:i + bs]].to(dev)
            xhat, mu, logvar = model(xb)
            loss, rec, kl, mse = vae_loss(xhat, xb, mu, logvar, mk, model.log_noise, beta)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            acc += np.array([loss.item(), rec.item(), kl.item(), mse.item()]) * len(xb)
        sched.step()
        acc /= len(order)
        model.eval()
        with torch.no_grad():
            v = np.zeros(4)
            for i in range(0, n_val, 1024):
                xb = Xt[val_idx[i:i + 1024]].to(dev)
                xhat, mu, logvar = model(xb)
                out = vae_loss(xhat, xb, mu, logvar, mk, model.log_noise, beta)
                v += np.array([o.item() for o in out]) * len(xb)
            v /= n_val
        rec_ = dict(epoch=ep + 1, beta=beta, loss=acc[0], rec=acc[1], kl=acc[2], mse=acc[3],
                    val_loss=v[0], val_kl=v[2], val_mse=v[3], noise_sigma=float(torch.exp(0.5 * model.log_noise.detach())),
                    seconds=time.time() - t0)
        hist.append(rec_)
        log(f"epoch {ep + 1:3d}/{cfg['epochs']}  beta {beta:.2f}  loss {acc[0]:9.1f}  KL {acc[2]:6.2f}  "
            f"mse {acc[3]:.4f}  val_mse {v[3]:.4f}  ({rec_['seconds']:.0f}s)")
    return hist


@torch.no_grad()
def encode_all(model, X, mask, dev, bs=1024):
    model.eval()
    mk = torch.from_numpy(mask.astype(np.float32)).to(dev)
    MU, LV, ERR = [], [], []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).unsqueeze(1).to(dev)
        mu, lv = model.enc(xb)
        xhat = model.dec(mu)                                    # reconstruction from the mean
        err = (((xb - xhat) ** 2) * mk).sum((1, 2, 3)) / mk.sum()
        MU.append(mu.cpu().numpy()); LV.append(lv.cpu().numpy()); ERR.append(err.cpu().numpy())
    return np.concatenate(MU), np.exp(0.5 * np.concatenate(LV)), np.concatenate(ERR)


# ============================================================================ NMF fractions
@torch.no_grad()
def nmf_fractions(model, mu, sig, keep, n_samples, dev, seed=0, bs=2048):
    """For the NMF decoder: weights w_k(z) and fractions f_k = w_k / sum_{j in keep} w_j,
    from the mean latent (mu) and from n_samples draws z = mu + sigma * eps.
    Returns w_mu (N,K), f_mu (N,len(keep)), f_std (N,len(keep))."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    W, Fm, Fs = [], [], []
    for i in range(0, len(mu), bs):
        m_ = torch.from_numpy(mu[i:i + bs]).to(dev); s_ = torch.from_numpy(sig[i:i + bs]).to(dev)
        w = model.dec.weights(m_)
        f = w[:, keep] / w[:, keep].sum(1, keepdim=True).clamp_min(1e-12)
        fs = []
        for _ in range(n_samples):
            eps = torch.randn(m_.shape, generator=g).to(dev)
            ws = model.dec.weights(m_ + s_ * eps)[:, keep]
            fs.append(ws / ws.sum(1, keepdim=True).clamp_min(1e-12))
        fs = torch.stack(fs)
        W.append(w.cpu().numpy()); Fm.append(f.cpu().numpy()); Fs.append(fs.std(0).cpu().numpy())
    return np.concatenate(W), np.concatenate(Fm), np.concatenate(Fs)


# ============================================================================ clustering
def fit_gmm(mu, k, k_range, seed, log):
    from sklearn.mixture import GaussianMixture
    ks = [k] if k else list(range(k_range[0], k_range[1] + 1))
    fits, bics = {}, {}
    for kk in ks:
        g = GaussianMixture(kk, covariance_type="full", n_init=3, random_state=seed, reg_covar=1e-5).fit(mu)
        fits[kk], bics[kk] = g, float(g.bic(mu))
        log(f"GMM K={kk:2d}  BIC {bics[kk]:12.1f}")
    best = min(bics, key=bics.get) if not k else k
    if not k and best == max(ks):
        log("WARNING: BIC keeps decreasing up to the largest K tried. On a continuous latent space this is "
            "common: choose K from the physics / eval.py instead (e.g. --k 6 or --k 8 with --reuse-model).")
    return fits[best], best, bics


def majority_filter(lab, n_iter=1):
    """3x3 majority vote; -1 (no data) is ignored and preserved."""
    out = lab.copy()
    K = lab.max() + 1
    for _ in range(n_iter):
        p = np.pad(out, 1, constant_values=-1)
        votes = np.zeros(out.shape + (K,), np.int16)
        for dy in range(3):
            for dx in range(3):
                w = p[dy:dy + out.shape[0], dx:dx + out.shape[1]]
                for k in range(K):
                    votes[..., k] += (w == k)
        new = votes.argmax(-1)
        out = np.where(lab >= 0, new, -1)
    return out


# ============================================================================ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def global_figures(out, hist, K, bics, cmp, mu, lab, area, names, nmf_basis=None, keep=None, sizes=None):
    """Figures that describe the whole model: training curves, cluster patterns, latent space, NMF basis."""
    plt = _plt()
    cols = plt.get_cmap("tab20" if K > 10 else "tab10")(np.arange(K))
    if hist:
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
        e = [h["epoch"] for h in hist]
        ax[0].plot(e, [h["mse"] for h in hist], label="train"); ax[0].plot(e, [h["val_mse"] for h in hist], label="validation")
        ax[0].set_title("Reconstruction MSE (valid pixels)"); ax[0].legend(frameon=False)
        ax[1].plot(e, [h["kl"] for h in hist]); ax[1].set_title("KL per pattern (nats)")
        ax[2].plot(e, [h["beta"] for h in hist]); ax[2].set_title("beta (KL annealing)")
        for a in ax: a.set_xlabel("epoch")
        fig.tight_layout(); fig.savefig(os.path.join(out, "training.png"), dpi=110); plt.close(fig)

    nc = min(K, 6); nr = int(np.ceil(K / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(2.3 * nc, 2.5 * nr), squeeze=False) if cmp is not None else (None, None)
    for k in range(nr * nc if cmp is not None else 0):
        a = ax[k // nc, k % nc]; a.set_xticks([]); a.set_yticks([])
        if k < K:
            a.imshow(cmp[k], cmap="inferno"); a.set_title(f"cluster {k} (n={sizes[k]})", fontsize=9, color=cols[k])
        else:
            a.axis("off")
    if cmp is not None:
        fig.tight_layout(); fig.savefig(os.path.join(out, "cluster_patterns.png"), dpi=110); plt.close(fig)

    from sklearn.decomposition import PCA
    p2 = PCA(2).fit_transform(mu)
    sub = np.random.default_rng(0).choice(len(p2), min(8000, len(p2)), replace=False)
    n_ax = 1 + (len(names) > 1) + (len(bics) > 1 and all(not isinstance(v, dict) for v in bics.values()))
    fig, ax = plt.subplots(1, n_ax, figsize=(5.5 * n_ax, 4.2), squeeze=False)
    ax = ax[0]
    # zoom on the bulk of the points (a few outlier patterns would squash the view)
    lo, hi = np.percentile(p2, 0.2, axis=0), np.percentile(p2, 99.8, axis=0)
    pad = 0.08 * (hi - lo)
    for a_ in ax[:1 + (len(names) > 1)]:
        a_.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); a_.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        a_.set_xlabel("PC 1"); a_.set_ylabel("PC 2")
    ax[0].scatter(p2[sub, 0], p2[sub, 1], c=cols[lab[sub]], s=3, linewidths=0)
    ax[0].set_title("Latent space (2D PCA of mu), colour = cluster" + ("" if cmp is not None else " (numbered per dataset)"), fontsize=10)
    if len(names) > 1:
        acols = plt.get_cmap("Set1")(np.arange(len(names)))
        for i, n in enumerate(names):
            s_ = sub[area[sub] == i]
            ax[1].scatter(p2[s_, 0], p2[s_, 1], color=acols[i], s=3, linewidths=0, label=n)
        ax[1].set_title("Latent space, colour = dataset", fontsize=10); ax[1].legend(markerscale=4, frameon=False, fontsize=8)
    if len(bics) > 1 and all(not isinstance(v, dict) for v in bics.values()):
        a = ax[-1]
        ks = sorted(bics); a.plot(ks, [bics[k] for k in ks], "o-"); a.axvline(K, ls=":", c="gray")
        a.set_title("GMM BIC (chosen K dotted)", fontsize=10); a.set_xlabel("K")
    fig.tight_layout(); fig.savefig(os.path.join(out, "latent.png"), dpi=110); plt.close(fig)

    if nmf_basis is not None:
        nb = len(nmf_basis); nc = min(nb, 8); nr = int(np.ceil(nb / nc))
        fig, ax = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.6 * nr), squeeze=False)
        for k in range(nr * nc):
            a = ax[k // nc, k % nc]; a.set_xticks([]); a.set_yticks([])
            if k < nb:
                a.imshow(np.sqrt(nmf_basis[k]), cmap="inferno")
                a.set_title(f"basis {k}" + ("" if k in keep else " (background)"), fontsize=9)
            else:
                a.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(out, "nmf_basis.png"), dpi=105); plt.close(fig)


def area_figures(out, res, adf, K, name, in_training):
    """Maps of one dataset: clusters, uncertainty, reconstruction error (+ NMF fractions)."""
    plt = _plt()
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(plt.get_cmap("tab20" if K > 10 else "tab10")(np.arange(K)))

    def show(a, img, title, **kw):
        a.imshow(img, interpolation="nearest", **kw)
        a.set_title(title, fontsize=10); a.set_xticks([]); a.set_yticks([])

    tag = "" if in_training else "  [NOT used for training]"
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.6))
    show(ax[0, 0], adf, f"{name}: virtual ADF{tag}", cmap="gray")
    show(ax[0, 1], np.ma.masked_less(res["labels"], 0), f"VAE + GMM clusters (K={K})", cmap=cmap, vmin=-0.5, vmax=K - 0.5)
    show(ax[0, 2], np.ma.masked_less(res["labels_smooth"], 0), "Clusters after 3x3 majority filter", cmap=cmap, vmin=-0.5, vmax=K - 0.5)
    im = ax[1, 0].imshow(res["entropy"], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax[1, 0].set_title("Uncertainty: normalised GMM entropy", fontsize=10); fig.colorbar(im, ax=ax[1, 0], shrink=0.75)
    im = ax[1, 1].imshow(np.nanmean(res["z_sigma"], -1), cmap="viridis", interpolation="nearest")
    ax[1, 1].set_title("Encoder uncertainty: mean sigma", fontsize=10); fig.colorbar(im, ax=ax[1, 1], shrink=0.75)
    re = res["recon_error"]
    im = ax[1, 2].imshow(re, cmap="inferno", vmax=np.nanpercentile(re, 99), interpolation="nearest")
    ax[1, 2].set_title("Reconstruction error (MSE)", fontsize=10); fig.colorbar(im, ax=ax[1, 2], shrink=0.75)
    for a in ax[1]: a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(out, "maps.png"), dpi=110); plt.close(fig)

    if "fractions" in res:
        keep = res["nmf_keep"]
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
        show(ax[0], adf, f"{name}: virtual ADF", cmap="gray")
        show(ax[1], np.ma.masked_less(res["dominant"], 0), "Dominant (non-background) component", cmap="tab10", vmin=-0.5, vmax=9.5)
        im = ax[2].imshow(res["impurity"], cmap="magma", vmin=0, vmax=0.6, interpolation="nearest")
        ax[2].set_title("Impurity = 1 - largest fraction", fontsize=10); fig.colorbar(im, ax=ax[2], shrink=0.8)
        im = ax[3].imshow(res["dominant_std"], cmap="viridis", vmax=np.nanpercentile(res["dominant_std"], 99), interpolation="nearest")
        ax[3].set_title("Uncertainty of the dominant fraction (std)", fontsize=10); fig.colorbar(im, ax=ax[3], shrink=0.8)
        for a in ax: a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(out, "nmf_maps.png"), dpi=110); plt.close(fig)

        nb = res["nmf_weights"].shape[-1]
        fig, ax = plt.subplots(2, nb, figsize=(2.5 * nb, 5.4), squeeze=False)
        for k in range(nb):
            show(ax[0, k], res["nmf_weights"][..., k], f"weight w{k}", cmap="viridis")
            if k in keep:
                show(ax[1, k], res["fractions"][..., keep.index(k)], f"fraction f{k}", cmap="magma", vmin=0, vmax=1)
            else:
                ax[1, k].axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(out, "nmf_weights.png"), dpi=100); plt.close(fig)


# ============================================================================ main
def load_datasets(folders, log, mask=None, renorm=None, fill=None):
    """Load one or more preprocess.py folders. With several datasets, only the detector pixels
    that are valid in ALL of them are used (common mask), and the per-pattern normalisation of
    preprocess.py (mean = 1 over its own mask) is redone over the common mask."""
    parts = [load_preprocessed(f, mmap=False) for f in folders]
    if len({p[0].shape[1:] for p in parts}) != 1:
        raise SystemExit("all datasets must have the same binned pattern size")
    common = np.logical_and.reduce([p[2] for p in parts])
    missing = None
    if mask is None:
        mask = common
    else:
        # applying a pretrained model: its input pixels are fixed. Pixels the model expects but the new
        # data do not have (e.g. a slightly smaller outer radius) are filled with the model's mean pattern,
        # so they carry no signal; leaving them at 0 would look like a huge anomaly to the encoder.
        missing = mask & ~common
        if missing.any():
            log(f"note: {int(missing.sum())} of the model's {int(mask.sum())} input pixels are invalid in the "
                "new data; filled with the model's mean pattern")
    X = np.concatenate([np.asarray(p[0], np.float32) for p in parts]) * mask
    area = np.concatenate([np.full(len(p[0]), i, np.int32) for i, p in enumerate(parts)])
    metas = [p[3] for p in parts]
    if renorm is None:
        renorm = len(parts) > 1
    if renorm:
        norms = {m.get("settings", {}).get("norm") for m in metas}
        bgsub = any("background_subtraction" in m for m in metas)
        if norms == {"mean"} and not bgsub:
            have = mask & common
            X = X / np.maximum(X[:, have].mean(1), 1e-12)[:, None, None] * mask
        log(f"common detector mask: {int(mask.sum())} px "
            f"(per dataset: {', '.join(str(int(p[2].sum())) for p in parts)})")
    if missing is not None and missing.any():
        X[:, missing] = 0.0 if fill is None else np.asarray(fill, np.float32)[missing]
    return X.astype(np.float32), mask, area, [p[1] for p in parts], metas, bool(renorm)


def run(cfg):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
    os.makedirs(cfg["out"], exist_ok=True)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    dev = pick_device(cfg["device"])

    folders = cfg["data"] if isinstance(cfg["data"], (list, tuple)) else [cfg["data"]]
    names = [os.path.basename(os.path.normpath(f)) for f in folders]
    multi = len(folders) > 1
    ck = None
    if cfg.get("model"):
        # apply a model trained elsewhere: architecture, input mask and scaling come from its checkpoint
        try:
            ck = torch.load(cfg["model"], map_location="cpu", weights_only=True)
        except Exception:
            ck = torch.load(cfg["model"], map_location="cpu", weights_only=False)
        for k in ("latent", "decoder", "n_basis"):
            cfg[k] = ck["cfg"][k]
        cfg["scale"] = ck.get("scale", cfg["scale"])
        if "mask" in ck:
            m_ck = np.asarray(ck["mask"], bool)
        elif cfg["decoder"] == "nmf":
            m_ck = ck["state_dict"]["dec.m"].cpu().numpy().reshape(64, 64) > 0
        else:      # older checkpoints: the mean pattern is 0 exactly outside the training mask
            m_ck = np.asarray(ck["mean_pattern"]) != 0
        ren = ck.get("renormalised", len(ck.get("datasets", [])) > 1)
        fill = np.asarray(ck["mean_pattern"], np.float32) if np.asarray(ck["mean_pattern"]).any() else None
        X_raw, mask, area, coords_l, metas, renorm = load_datasets(folders, log, mask=m_ck, renorm=ren, fill=fill)
        cfg["train_on"] = "__none__"
        log(f"pretrained model {cfg['model']} (trained on {ck.get('trained_on')}); nothing is trained here")
    else:
        X_raw, mask, area, coords_l, metas, renorm = load_datasets(folders, log)

    # which datasets are used for training (the others are only encoded: leave-one-area-out)
    if cfg["train_on"] == "__none__":
        tr_ids = []
    elif cfg["train_on"]:
        tr_names = [t.strip() for t in cfg["train_on"].split(",")]
        tr_ids = [i for i, n in enumerate(names) if n in tr_names or str(i) in tr_names]
        if not tr_ids:
            raise SystemExit(f"--train-on {cfg['train_on']} matches none of {names}")
    else:
        tr_ids = list(range(len(names)))
    train_idx = np.where(np.isin(area, tr_ids))[0]
    if cfg["subsample"] < 1.0 and ck is None:
        rng = np.random.default_rng(cfg["seed"])
        train_idx = np.sort(rng.choice(train_idx, int(cfg["subsample"] * len(train_idx)), replace=False))
    log(f"datasets: {names}; training on {[names[i] for i in tr_ids]} ({len(train_idx)} patterns)")

    # Model input. The patterns differ from each other by little: centring on the mean pattern
    # and dividing by one global std makes the optimisation much easier without changing the
    # relative weight of the pixels. The NMF decoder needs non-negative data: raw patterns.
    scale = "none" if cfg["decoder"] == "nmf" else cfg["scale"]
    if scale == "center":
        if ck is not None:
            mean_pat, gstd = np.asarray(ck["mean_pattern"], np.float32), float(ck["global_std"])
        else:
            mean_pat = X_raw[train_idx].mean(0)
            gstd = float((X_raw[train_idx][:, mask] - mean_pat[mask]).std())
        X = ((X_raw - mean_pat) / gstd * mask).astype(np.float32)
    else:
        mean_pat, gstd = np.zeros(X_raw.shape[1:], np.float32), 1.0
        X = X_raw
    log(f"input scaling: {scale}" + (f" (global std {gstd:.4f})" if scale == "center" else "")
        + f"; data {X.shape}, valid px {int(mask.sum())}, device {dev}")

    if ck is not None:
        nmf_init = None
    elif cfg["nmf_init"] == "auto" and cfg["decoder"] == "nmf":
        # NMF computed here on the same input the VAE sees (training patterns only)
        from sklearn.decomposition import NMF
        nmf = NMF(cfg["n_basis"], init="nndsvda", max_iter=400, random_state=cfg["seed"])
        nmf.fit(np.clip(X_raw[train_idx][:, mask], 0, None))
        nmf_init = np.zeros((cfg["n_basis"], *mask.shape), np.float32); nmf_init[:, mask] = nmf.components_
        np.save(os.path.join(cfg["out"], "nmf_init_used.npy"), nmf_init)
        log(f"NMF initialisation computed here: K={cfg['n_basis']}, saved as nmf_init_used.npy")
    else:
        nmf_init = np.nan_to_num(np.load(cfg["nmf_init"]), nan=0.0) if cfg["nmf_init"] else None   # HyperSpy puts NaN on masked px
    if nmf_init is not None and nmf_init.ndim == 2 and nmf_init.shape[1] == mask.sum():   # (K, n_valid) -> images
        full = np.zeros((len(nmf_init), *mask.shape), np.float32); full[:, mask] = nmf_init; nmf_init = full
    n_basis = len(nmf_init) if nmf_init is not None else cfg["n_basis"]
    if ck is not None and cfg["decoder"] == "nmf":
        n_basis = ck["state_dict"]["dec.H"].shape[0]
    model = VAE(cfg["latent"], cfg["decoder"], n_basis, X.shape[-1], nmf_init, mask).to(dev)
    log(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, decoder {cfg['decoder']}")

    mpath = os.path.join(cfg["out"], "model.pt")
    if ck is not None:
        model.load_state_dict(ck["state_dict"]); hist = ck["history"]
    elif cfg["reuse_model"] and os.path.exists(mpath):
        try:
            ck = torch.load(mpath, map_location=dev, weights_only=True)
        except Exception:   # older checkpoints written by this same script
            ck = torch.load(mpath, map_location=dev, weights_only=False)
        model.load_state_dict(ck["state_dict"]); hist = ck["history"]
        log("model loaded, training skipped")
    else:
        hist = train(model, X[train_idx], mask, cfg, dev, log)
        hist = [{k: float(v) if k != "epoch" else int(v) for k, v in h.items()} for h in hist]
        torch.save(dict(state_dict=model.state_dict(), history=hist, cfg=cfg, datasets=names,
                        trained_on=[names[i] for i in tr_ids],
                        mean_pattern=torch.from_numpy(np.asarray(mean_pat, np.float32)),
                        global_std=float(gstd), scale=scale,
                        mask=torch.from_numpy(mask.astype(np.uint8)), renormalised=renorm), mpath)

    mu, sig, err = encode_all(model, X, mask, dev)
    log(f"encoded: mean sigma {sig.mean():.3f}, active latent dims "
        f"{int(((mu.var(0)) > 0.05).sum())}/{mu.shape[1]} (var of mu > 0.05)")

    # Clustering of the latent codes.
    #   global   : one GMM fitted on the training patterns, applied to every pattern
    #              (clusters are shared between datasets, but a dataset with structures never seen
    #              in training is forced into the known clusters)
    #   per-area : one GMM per dataset, fitted on that dataset alone. The encoder is shared; only the
    #              grouping is redone. This is the mode for new samples.
    #   pretrained: the GMM saved with --model (gmm.pkl next to model.pt)
    import pickle
    mode = cfg["gmm"]
    n_areas = len(names)
    K_area, bics = [0] * n_areas, {}
    lab = np.zeros(len(mu), int); ent = np.zeros(len(mu)); gam_l = [None] * n_areas
    if mode == "per-area":
        for i in range(n_areas):
            sel = area == i
            log(f"GMM for {names[i]}")
            g, K_area[i], bics[names[i]] = fit_gmm(mu[sel], cfg["k"], cfg["k_range"], cfg["seed"], log)
            gam_l[i] = g.predict_proba(mu[sel])
        K = max(K_area)
    else:
        if mode == "pretrained":
            if ck is None:
                raise SystemExit("--gmm pretrained needs --model")
            with open(os.path.join(os.path.dirname(cfg["model"]), "gmm.pkl"), "rb") as fh:
                gmm = pickle.load(fh)
            K = gmm.n_components
        else:
            pool = train_idx if len(train_idx) else np.arange(len(mu))
            fit_idx = pool if len(pool) <= 60000 else np.random.default_rng(0).choice(pool, 60000, replace=False)
            gmm, K, bics = fit_gmm(mu[fit_idx], cfg["k"], cfg["k_range"], cfg["seed"], log)
        with open(os.path.join(cfg["out"], "gmm.pkl"), "wb") as fh:
            pickle.dump(gmm, fh)
        for i in range(n_areas):
            gam_l[i] = gmm.predict_proba(mu[area == i])
        K_area = [K] * n_areas
    for i in range(n_areas):
        sel = area == i
        lab[sel] = gam_l[i].argmax(1)
        ent[sel] = -(gam_l[i] * np.log(np.clip(gam_l[i], 1e-12, 1))).sum(1) / np.log(max(K_area[i], 2))
    shared_clusters = mode != "per-area"
    if shared_clusters:
        cmp = np.stack([X_raw[lab == k].mean(0) if (lab == k).any() else np.zeros(X.shape[1:]) for k in range(K)]).astype(np.float32)
        sizes = [int((lab == k).sum()) for k in range(K)]
        np.save(os.path.join(cfg["out"], "cluster_mean_patterns.npy"), cmp)

    nmf = None
    if cfg["decoder"] == "nmf":
        basis = model.dec.basis().detach().cpu().numpy()
        np.save(os.path.join(cfg["out"], "nmf_basis.npy"), basis)
        bgr = [int(b) for b in str(cfg["background"]).split(",") if b.strip() != ""] if cfg["background"] else []
        keep = [k for k in range(len(basis)) if k not in bgr]
        w, f, fstd = nmf_fractions(model, mu, sig, keep, cfg["n_samples"], dev, cfg["seed"])
        imp = 1.0 - f.max(1)                                  # 0 = one component only
        dom = np.array(keep)[f.argmax(1)]                     # dominant (non-background) component
        dstd = fstd[np.arange(len(f)), f.argmax(1)]           # uncertainty of the dominant fraction
        sgn = w[:, keep].sum(1)                               # how much non-background signal there is
        nmf = dict(basis=basis, keep=keep, bgr=bgr, w=w, f=f, fstd=fstd, imp=imp, dom=dom, dstd=dstd, sgn=sgn)
        log(f"NMF fractions: background {bgr}, kept {keep}, mean impurity {imp.mean():.3f}")

    per_area = {}
    for i, name in enumerate(names):
        sel = area == i
        c, nav = coords_l[i], metas[i]["nav_shape"]
        o = os.path.join(cfg["out"], name) if multi else cfg["out"]
        os.makedirs(o, exist_ok=True)
        L = to_map(lab[sel], c, nav, fill=-1).astype(int)
        res = dict(labels=L, labels_smooth=majority_filter(L, cfg["smooth_iter"]) if cfg["smooth_iter"] else L,
                   probs=to_map(gam_l[i], c, nav).astype(np.float32), entropy=to_map(ent[sel], c, nav).astype(np.float32),
                   z_mu=to_map(mu[sel], c, nav).astype(np.float32), z_sigma=to_map(sig[sel], c, nav).astype(np.float32),
                   recon_error=to_map(err[sel], c, nav).astype(np.float32))
        if nmf is not None:
            res.update(nmf_weights=to_map(nmf["w"][sel], c, nav).astype(np.float32),
                       fractions=to_map(nmf["f"][sel], c, nav).astype(np.float32),
                       fraction_std=to_map(nmf["fstd"][sel], c, nav).astype(np.float32),
                       impurity=to_map(nmf["imp"][sel], c, nav).astype(np.float32),
                       dominant=to_map(nmf["dom"][sel], c, nav, fill=-1).astype(int),
                       dominant_std=to_map(nmf["dstd"][sel], c, nav).astype(np.float32),
                       signal=to_map(nmf["sgn"][sel], c, nav).astype(np.float32))
        for k, v in res.items():
            np.save(os.path.join(o, f"{k}.npy"), v)
        if not shared_clusters:
            np.save(os.path.join(o, "cluster_mean_patterns.npy"), np.stack(
                [X_raw[sel][lab[sel] == k].mean(0) if (lab[sel] == k).any() else np.zeros(X.shape[1:])
                 for k in range(K_area[i])]).astype(np.float32))
        if nmf is not None:
            res["nmf_keep"] = nmf["keep"]
        per_area[name] = dict(n_patterns=int(sel.sum()), used_for_training=i in tr_ids,
                              mean_recon_error=float(err[sel].mean()), mean_sigma=float(sig[sel].mean()),
                              mean_entropy=float(ent[sel].mean()), K=int(K_area[i]),
                              cluster_share={int(k): round(float((lab[sel] == k).mean()), 4) for k in range(K_area[i])})
        try:
            adf = np.load(os.path.join(folders[i], "maps.npz"))["adf"]
            area_figures(o, res, adf, K_area[i], name, i in tr_ids)
        except Exception as ex:      # figures are a convenience, never a reason to fail
            log(f"figures for {name} skipped: {ex}")

    summary = dict(
        data=[os.path.abspath(f) for f in folders], trained_on=[names[i] for i in tr_ids],
        n_training_patterns=int(len(train_idx)), K=int(K), gmm=mode, pretrained_model=cfg.get("model"),
        bic=bics, cluster_sizes=sizes if shared_clusters else None,
        mean_entropy=float(ent.mean()), mean_sigma=float(sig.mean()), active_dims=int((mu.var(0) > 0.05).sum()),
        per_dataset=per_area, final=hist[-1] if hist else None, settings={k: v for k, v in cfg.items()},
        nmf=None if nmf is None else dict(background=nmf["bgr"], kept=nmf["keep"], mean_impurity=float(nmf["imp"].mean()),
                                          mean_dominant_std=float(nmf["dstd"].mean())),
        runtime_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(cfg["out"], "results.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    try:
        global_figures(cfg["out"], hist if ck is None else [], K, bics if shared_clusters else {},
                       cmp if shared_clusters else None, mu, lab, area, names,
                       nmf["basis"] if nmf else None, nmf["keep"] if nmf else None,
                       sizes if shared_clusters else None)
    except Exception as ex:
        log(f"global figures skipped: {ex}")
    for n, d in per_area.items():
        log(f"{n:>12s}: {'train' if d['used_for_training'] else 'HELD OUT':8s} mean recon error {d['mean_recon_error']:.4f}, "
            f"mean sigma {d['mean_sigma']:.3f}")
    log(f"done: K={K}, outputs in {cfg['out']}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+", help="one or more output folders of preprocess.py")
    ap.add_argument("--train-on", default="", help="comma list of dataset folder names (or indices) used for "
                    "training; the others are only encoded (leave-one-area-out). Default: all")
    ap.add_argument("--subsample", type=float, default=1.0, help="random fraction of the training patterns to use")
    ap.add_argument("--out", required=True)
    ap.add_argument("--latent", type=int, default=8, help="latent dimension d")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=10, help="epochs of linear KL annealing 0 -> beta")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--decoder", choices=["conv", "nmf"], default="conv")
    ap.add_argument("--scale", choices=["center", "none"], default="center",
                    help="center: subtract the mean pattern and divide by one global std (conv decoder)")
    ap.add_argument("--n-basis", type=int, default=8, help="basis patterns for --decoder nmf")
    ap.add_argument("--nmf-init", default=None,
                    help=".npy with NMF components (K,64,64) or (K,n_valid), or 'auto' to compute them here (K = --n-basis)")
    ap.add_argument("--background", default="", help="NMF components excluded from the fractions, e.g. 0,5")
    ap.add_argument("--n-samples", type=int, default=20, help="latent draws for the fraction uncertainty")
    ap.add_argument("--k", type=int, default=0, help="GMM components; 0 = choose by BIC in --k-range")
    ap.add_argument("--k-range", type=int, nargs=2, default=[3, 12])
    ap.add_argument("--smooth-iter", type=int, default=1, help="3x3 majority filter passes (0 = none)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse-model", action="store_true")
    ap.add_argument("--model", default=None, help="model.pt of a previous run: encode --data with it, no training")
    ap.add_argument("--gmm", choices=["global", "per-area", "pretrained"], default="global",
                    help="global: one GMM fitted on the training patterns; per-area: one GMM per dataset "
                         "(for new samples); pretrained: the GMM saved next to --model")
    a = vars(ap.parse_args())
    run(a)


if __name__ == "__main__":
    main()
