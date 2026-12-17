"""
nmf_mixing.py - does NMF measure how MIXED a pixel is? (validation on synthetic data with known fractions)

At a grain boundary the beam crosses two crystals and the pattern is a sum of two pure patterns:
    pattern = f_A * pattern_A + f_B * pattern_B ,   f_A + f_B = 1
NMF models exactly this sum, so its weights should give the fractions f. This script checks it
against the generator's ground truth (class_weights = true fraction of each class per pixel).

The sum is linear in INTENSITY, so the fraction methods use data preprocessed WITHOUT the log
(preprocess.py --transform none). The conv VAE (clustering) uses the log version.

Methods compared
  NMF        sklearn NMF (K = number of classes) fitted on the training sets, applied to each set
  NMF-VAE    vae.py --decoder nmf: same linear model, but the weights come from the VAE latent code,
             and 30 latent draws give a standard deviation of every fraction (its uncertainty)
  + endmembers  NMF has a known ambiguity: its basis patterns are not necessarily the pure patterns
             (a basis can be "pure A minus some shared background", etc.), which compresses the
             fractions towards the middle. Fix, unsupervised, as in hyperspectral unmixing: take
             the 2% of training pixels where a component is strongest as estimates of the pure
             pattern ("endmember") and re-express every pattern (NMF) or every basis (NMF-VAE,
             for each latent draw) with non-negative least squares on these endmembers.
  oracle     non-negative least squares with the TRUE pure patterns (mean of the pure training pixels):
             the best a linear unmixing can do with this noise; an upper reference
  conv VAE   (only for "is this pixel mixed?") GMM entropy, encoder sigma, reconstruction error

NMF components have no names: each is matched to a class on the training sets (Hungarian
assignment on the correlation between estimated and true fraction maps).

Outputs in --out: mixing.json (all numbers), pair_dense.png, maps_<set>.png, mixed_auroc.png
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.metrics import roc_auc_score

MIXED = 0.95   # a pixel is "mixed" if its dominant class has less than 95% of the signal


def load(folder, m):
    """Patterns restricted to the detector pixels m (common to all sets), renormalised to mean 1."""
    X = np.load(os.path.join(folder, "X.npy"))
    c = np.load(os.path.join(folder, "coords.npy"))
    meta = json.load(open(os.path.join(folder, "meta.json")))
    g = np.load(os.path.join(folder, "ground_truth.npz"))
    W = g["class_weights"][c[:, 0], c[:, 1]]
    if W.shape[1] < 3:       # pair / pair_dense: only classes A and B
        W = np.concatenate([W, np.zeros((len(W), 3 - W.shape[1]))], 1)
    gt = dict(W=W, dom=g["dominant_fraction"][c[:, 0], c[:, 1]], cls=g["dominant_class"][c[:, 0], c[:, 1]],
              tie=g["tie"][c[:, 0], c[:, 1]])
    X = X[:, m]
    X = X / np.maximum(X.mean(1, keepdims=True), 1e-12)
    return X, c, tuple(meta["nav_shape"]), gt


def unit_mean_fractions(w, H):
    """Weights -> fractions of the signal, with every basis pattern scaled to mean 1."""
    w = w * H.mean(1)[None, :]
    return w / np.maximum(w.sum(1, keepdims=True), 1e-12)


def match(F, W):
    """Permutation of the columns of F that best matches the true fractions W (Hungarian on correlation)."""
    C = np.array([[np.corrcoef(F[:, i], W[:, j])[0, 1] if F[:, i].std() > 0 else -1 for j in range(W.shape[1])]
                  for i in range(F.shape[1])])
    r, c = linear_sum_assignment(-np.nan_to_num(C, nan=-1))
    perm = np.zeros(W.shape[1], int); perm[c] = r
    return perm, C


def endmembers(X, F, q=0.02):
    """Unsupervised pure-pattern estimates: mean of the q fraction of pixels where each component is largest."""
    T = []
    for k in range(F.shape[1]):
        top = np.argsort(-F[:, k])[:max(5, int(q * len(F)))]
        T.append(X[top].mean(0))
    T = np.stack(T)
    return T / T.mean(1, keepdims=True)


def nnls_fractions(X, T):
    o = np.array([nnls(T.T, x)[0] for x in X])
    return o / np.maximum(o.sum(1, keepdims=True), 1e-12)


def nmfvae_draws(model_path, zmu, zsig, n, seed=0):
    """Weights w(z) of the NMF-VAE decoder for the mean latent and for n draws z = mu + sigma*eps."""
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vae as V
    try:
        ck = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    mask = sd["dec.m"].numpy().reshape(64, 64) > 0
    model = V.VAE(ck["cfg"]["latent"], "nmf", sd["dec.H"].shape[0], 64, None, mask)
    model.load_state_dict(sd); model.eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        mu, sg = torch.from_numpy(zmu).float(), torch.from_numpy(zsig).float()
        w0 = model.dec.weights(mu).numpy()
        ws = np.stack([model.dec.weights(mu + sg * torch.randn(mu.shape, generator=g)).numpy() for _ in range(n)])
        H = model.dec.basis().numpy().reshape(len(w0[0]), -1)
    return w0, ws, H


def vae_area(run, name, key):
    p = os.path.join(run, name, key + ".npy")
    return np.load(p) if os.path.exists(p) else None


def scores(F, gt, extra=None):
    """Fraction and mixing scores of one method on one set (F: fractions per pattern, classes in GT order)."""
    W, dom, cls, tie = gt["W"], gt["dom"], gt["cls"], gt["tie"]
    imp_t, imp_e = 1 - dom, 1 - F.max(1)
    mixed = dom < MIXED
    s = dict(fraction_mae=float(np.abs(F - W).mean()),
             impurity_mae=float(np.abs(imp_e - imp_t).mean()),
             impurity_spearman=float(spearmanr(imp_e, imp_t)[0]),
             dominant_accuracy=float((F.argmax(1) == cls)[~tie].mean()),
             auroc_mixed=float(roc_auc_score(mixed, imp_e)) if 0 < mixed.mean() < 1 else None,
             mixed_fraction_true=float(mixed.mean()))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="training sets, linear preprocessing")
    ap.add_argument("--eval", nargs="+", required=True, help="evaluation sets, linear preprocessing")
    ap.add_argument("--nmfvae-train", required=True, help="vae.py --decoder nmf run on the training sets")
    ap.add_argument("--nmfvae-eval", required=True, help="the same model applied (--model) to the evaluation sets")
    ap.add_argument("--vae-eval", default=None, help="conv VAE applied to the LOG versions of the evaluation sets")
    ap.add_argument("--log-suffix", default=("_lin", "_log"), nargs=2, help="names of lin/log versions")
    ap.add_argument("--n-classes", type=int, default=3)
    ap.add_argument("--n-draws", type=int, default=30, help="latent draws for the NMF-VAE uncertainty")
    ap.add_argument("--map-sets", nargs="*", default=[], help="sets for which to draw maps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    K = a.n_classes
    name = lambda f: os.path.basename(os.path.normpath(f))

    # ------------------------------------------------ fit on the training sets
    common = np.logical_and.reduce([np.load(os.path.join(f, "mask.npy")) for f in a.train + a.eval])
    print(f"common detector mask: {int(common.sum())} pixels")
    tr = [load(f, common) for f in a.train]
    Xtr = np.concatenate([t[0] for t in tr]); Wtr = np.concatenate([t[3]["W"] for t in tr])
    dom_tr = np.concatenate([t[3]["dom"] for t in tr]); cls_tr = np.concatenate([t[3]["cls"] for t in tr])
    nmf = NMF(K, init="nndsvda", max_iter=600, random_state=0).fit(np.clip(Xtr, 0, None))
    H = nmf.components_
    perm_nmf, C_nmf = match(unit_mean_fractions(nmf.transform(np.clip(Xtr, 0, None)), H), Wtr)
    T = np.stack([Xtr[(cls_tr == k) & (dom_tr >= 0.999)].mean(0) for k in range(K)])   # true pure patterns
    T = T / T.mean(1, keepdims=True)

    def oracle(X):
        return np.array([nnls(T.T, x)[0] for x in X])

    # NMF-VAE: match its basis patterns to classes on the training sets
    Ftr_v = np.concatenate([vae_area(a.nmfvae_train, name(f), "fractions")[t[1][:, 0], t[1][:, 1]]
                            for f, t in zip(a.train, tr)])
    perm_v, C_v = match(Ftr_v, Wtr)
    F_nmf_tr = unit_mean_fractions(nmf.transform(np.clip(Xtr, 0, None)), H)[:, perm_nmf]
    T_nmf = endmembers(Xtr, F_nmf_tr)                 # class order (names only from the matching)
    T_v = endmembers(Xtr, Ftr_v[:, perm_v])
    model_path = os.path.join(a.nmfvae_train, "model.pt")
    _, _, Hv = nmfvae_draws(model_path, np.zeros((1, 8), np.float32), np.zeros((1, 8), np.float32), 1)
    Hc = Hv[:, common.ravel()]
    Hc = Hc / Hc.mean(1, keepdims=True)
    # basis k ~ sum_j B[k, j] * endmember j. Ordinary least squares, NOT non-negative: the NMF basis
    # patterns are usually "sparser" than the pure patterns (outside their cone), so expressing a basis
    # with the endmembers needs some negative coefficients.
    B = np.linalg.lstsq(T_v.T, Hc.T, rcond=None)[0].T
    res_B = B
    res = dict(matching=dict(nmf_correlation=C_nmf.round(3).tolist(), nmfvae_correlation=C_v.round(3).tolist(),
                             nmf_perm=perm_nmf.tolist(), nmfvae_perm=perm_v.tolist(),
                             nmfvae_basis_in_endmembers=B.round(3).tolist()), sets={})

    # ------------------------------------------------ evaluate
    keep = {}
    for f in a.eval:
        n = name(f)
        X, c, nav, gt = load(f, common)
        F = {"NMF": unit_mean_fractions(nmf.transform(np.clip(X, 0, None)), H)[:, perm_nmf]}
        o = oracle(X); F["oracle"] = o / np.maximum(o.sum(1, keepdims=True), 1e-12)
        fv = vae_area(a.nmfvae_eval, n, "fractions")[c[:, 0], c[:, 1]][:, perm_v]
        sv = vae_area(a.nmfvae_eval, n, "fraction_std")[c[:, 0], c[:, 1]][:, perm_v]
        F["NMF-VAE"] = fv
        F["NMF + endmembers"] = nnls_fractions(X, T_nmf)
        zmu = vae_area(a.nmfvae_eval, n, "z_mu")[c[:, 0], c[:, 1]]
        zsg = vae_area(a.nmfvae_eval, n, "z_sigma")[c[:, 0], c[:, 1]]
        w0, wsd, _ = nmfvae_draws(model_path, zmu, zsg, a.n_draws)
        norm = lambda w: w / np.maximum(w.sum(-1, keepdims=True), 1e-12)
        F["NMF-VAE + endmembers"] = norm(np.clip(w0 @ B, 0, None))
        sv_em = norm(np.clip(wsd @ B, 0, None)).std(0)
        r = {m: scores(Fm, gt) for m, Fm in F.items()}
        de = F["NMF-VAE + endmembers"].argmax(1)
        ee = np.abs(F["NMF-VAE + endmembers"][np.arange(len(de)), de] - gt["W"][np.arange(len(de)), de])
        r["NMF-VAE + endmembers"]["spearman_std_vs_error"] = float(spearmanr(sv_em[np.arange(len(de)), de], ee)[0])
        # does the NMF-VAE standard deviation of the dominant fraction predict its actual error?
        d = fv.argmax(1)
        err = np.abs(fv[np.arange(len(fv)), d] - gt["W"][np.arange(len(fv)), d])
        r["NMF-VAE"]["spearman_std_vs_error"] = float(spearmanr(sv[np.arange(len(sv)), d], err)[0])
        mixed = gt["dom"] < MIXED
        r["NMF-VAE"]["auroc_mixed_from_std"] = float(roc_auc_score(mixed, sv[np.arange(len(sv)), d])) \
            if 0 < mixed.mean() < 1 else None
        if a.vae_eval:
            nl = n.replace(a.log_suffix[0], a.log_suffix[1])
            vae = {}
            for key, lab in [("entropy", "GMM entropy"), ("z_sigma", "encoder sigma"), ("recon_error", "recon error")]:
                v = vae_area(a.vae_eval, nl, key)
                if v is None:
                    continue
                v = v.mean(-1) if v.ndim == 3 else v
                v = v[c[:, 0], c[:, 1]]
                vae[lab] = float(roc_auc_score(mixed, v)) if 0 < mixed.mean() < 1 else None
            r["conv VAE (auroc_mixed)"] = vae
        res["sets"][n] = r
        keep[n] = dict(F=F, std=sv, std_em=sv_em, c=c, nav=nav, gt=gt)

    with open(os.path.join(a.out, "mixing.json"), "w") as fh:
        json.dump(res, fh, indent=2)

    # ------------------------------------------------ print a summary
    methods = ["NMF", "NMF + endmembers", "NMF-VAE", "NMF-VAE + endmembers", "oracle"]
    print("methods: " + " / ".join(methods))
    print(f"{'set':>26s} | {'fraction MAE':^40s} | {'AUROC mixed (+ conv VAE GMM entropy)':^44s}")
    for n, r in res["sets"].items():
        fm = " / ".join(f"{r[m]['fraction_mae']:.3f}" for m in methods)
        am = " / ".join(f"{r[m]['auroc_mixed']:.2f}" if r[m]['auroc_mixed'] is not None else "  - " for m in methods)
        ve = r.get("conv VAE (auroc_mixed)", {}).get("GMM entropy")
        print(f"{n:>26s} | {fm:^40s} | {am} / {ve:.2f}" if ve is not None else f"{n:>26s} | {fm:^40s} | {am}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"NMF": "#9ec5f0", "NMF + endmembers": "#2a78d6", "NMF-VAE": "#f0b48a",
           "NMF-VAE + endmembers": "#d8590f", "oracle": "#8a8a8a"}

    def clean(ax):
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)

    # ------------------------------------------------ pair_dense: fraction curve and honesty of the std
    for n, k in keep.items():
        if "pair_dense" not in n:
            continue
        reps, lev = k["nav"]
        fB_true = k["gt"]["W"][:, 1].reshape(reps, lev)[0]
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
        out = {}
        for m in methods:
            fB = k["F"][m][:, 1].reshape(reps, lev)
            mu, sd = fB.mean(0), fB.std(0)
            ax[0].plot(fB_true, mu, c=COL[m], lw=2, label=m)
            ax[0].fill_between(fB_true, mu - sd, mu + sd, color=COL[m], alpha=0.18, lw=0)
            out[m] = dict(mae_single=float(np.abs(fB - fB_true[None]).mean()),
                          max_bias=float(np.abs(mu - fB_true).max()),
                          slope=float(np.polyfit(fB_true, mu, 1)[0]),
                          mean_noise_std=float(sd.mean()))
        ax[0].plot([0, 1], [0, 1], ls=":", c="#b5b5b5", lw=1)
        ax[0].set_xlabel("true fraction of class B"); ax[0].set_ylabel("estimated fraction of class B")
        ax[0].set_title(f"{n}: estimate (line) and spread over {reps} repeats (band)", fontsize=10)
        ax[0].legend(frameon=False, fontsize=8); clean(ax[0])
        sdB = k["std_em"][:, 1].reshape(reps, lev).mean(0)
        emp = k["F"]["NMF-VAE + endmembers"][:, 1].reshape(reps, lev).std(0)
        col = COL["NMF-VAE + endmembers"]
        ax[1].plot(fB_true, emp, c=col, lw=2, label="actual spread over repeats (NMF-VAE + endmembers)")
        ax[1].plot(fB_true, sdB, c=col, lw=2, ls="--", label="std declared by the model (latent draws)")
        ax[1].plot(fB_true, k["F"]["oracle"][:, 1].reshape(reps, lev).std(0), c=COL["oracle"], lw=1.5,
                   label="actual spread of the oracle (noise floor)")
        ax[1].set_xlabel("true fraction of class B"); ax[1].set_ylabel("standard deviation of the fraction")
        ax[1].set_title("Is the declared uncertainty honest?", fontsize=10)
        ax[1].legend(frameon=False, fontsize=8); clean(ax[1]); ax[1].set_ylim(bottom=0)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "pair_dense.png"), dpi=120); plt.close(fig)
        out["NMF-VAE + endmembers"]["declared_std_mean"] = float(sdB.mean())
        out["NMF-VAE + endmembers"]["declared_over_actual"] = float(sdB.mean() / max(emp.mean(), 1e-12))
        res["pair_dense"] = out
        print("pair_dense:", json.dumps(out, indent=None))

    # ------------------------------------------------ maps
    for n in a.map_sets:
        if n not in keep:
            continue
        k = keep[n]; nav = k["nav"]; c = k["c"]

        def m2(v):
            img = np.full(nav, np.nan); img[c[:, 0], c[:, 1]] = v; return img
        panels = [("true impurity (1 - dominant fraction)", m2(1 - k["gt"]["dom"]), "magma", (0, 0.6))]
        for m in ["NMF", "NMF-VAE + endmembers", "oracle"]:
            panels.append((f"{m}: estimated impurity", m2(1 - k["F"][m].max(1)), "magma", (0, 0.6)))
        d = k["F"]["NMF-VAE + endmembers"].argmax(1)
        panels.append(("NMF-VAE + endm.: std of dominant fraction", m2(k["std_em"][np.arange(len(d)), d]), "viridis", None))
        if a.vae_eval:
            v = vae_area(a.vae_eval, n.replace(a.log_suffix[0], a.log_suffix[1]), "entropy")
            if v is not None:
                panels.append(("conv VAE: GMM entropy", v, "magma", (0, 1)))
        fig, ax = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.9))
        for a_, (t, img, cm, lim) in zip(ax, panels):
            im = a_.imshow(img, cmap=cm, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1],
                           interpolation="nearest")
            a_.set_title(t, fontsize=8); a_.set_xticks([]); a_.set_yticks([])
            fig.colorbar(im, ax=a_, shrink=0.7)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"maps_{n}.png"), dpi=110); plt.close(fig)

    # ------------------------------------------------ AUROC for "is the pixel mixed?" across sets
    sets = [n for n in res["sets"] if res["sets"][n]["NMF"]["auroc_mixed"] is not None]
    series = [("NMF impurity", lambda r: r["NMF"]["auroc_mixed"], COL["NMF"]),
              ("NMF + endmembers impurity", lambda r: r["NMF + endmembers"]["auroc_mixed"], COL["NMF + endmembers"]),
              ("NMF-VAE + endmembers impurity", lambda r: r["NMF-VAE + endmembers"]["auroc_mixed"], COL["NMF-VAE + endmembers"]),
              ("oracle impurity", lambda r: r["oracle"]["auroc_mixed"], COL["oracle"])]
    if a.vae_eval:
        series.append(("conv VAE GMM entropy", lambda r: r.get("conv VAE (auroc_mixed)", {}).get("GMM entropy"), "#1baf7a"))
    fig, ax = plt.subplots(figsize=(max(7, 0.8 * len(sets) + 3), 4.2))
    x = np.arange(len(sets))
    for lab, fn, col in series:
        y = np.array([fn(res["sets"][s]) if fn(res["sets"][s]) is not None else np.nan for s in sets], float)
        ax.plot(x, y, "o", ms=8, mec="white", mew=1.3, color=col, label=f"{lab} (mean {np.nanmean(y):.2f})")
    ax.axhline(0.5, ls=":", c="#b5b5b5", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([s.replace("_lin", "") for s in sets], rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.02); ax.set_ylabel("AUROC: mixed (< 95% one class) vs pure pixels")
    ax.set_title("Which signal finds the truly mixed pixels?", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left"); clean(ax)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "mixed_auroc.png"), dpi=120); plt.close(fig)

    with open(os.path.join(a.out, "mixing.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"written {a.out}/mixing.json, pair_dense.png, mixed_auroc.png, maps_*.png")


if __name__ == "__main__":
    main()
