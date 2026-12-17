"""
nmf_real.py - mixing fractions on real data with NMF + endmembers (the method validated by nmf_mixing.py).

For every dataset (preprocessed WITHOUT the log: preprocess.py --transform none):
  1. NMF with K components on that dataset;
  2. endmembers = mean of the 2% of patterns where each component is strongest (estimated pure patterns);
  3. fractions of every pattern = non-negative least squares on the endmembers, normalised to sum 1;
  4. optional: an NMF-VAE run on the same dataset (vae.py --decoder nmf) re-expressed on the same
     endmembers gives, from 30 latent draws, a standard deviation of every fraction.
There is no ground truth here: the checks are physical. Fractions should be ~1 inside grains,
change smoothly across a boundary, and each endmember should look like one crystal's pattern.
Diffuse background: on real data one endmember is usually the smooth diffuse/amorphous pattern
(no Bragg spots). Its share changes with thickness and amorphous material, not with crystal mixing,
so "crystal impurity" is computed over the crystalline endmembers only. --background auto sorts the
endmembers by spot contrast (pattern minus its radial average) and takes those below the largest
jump among the lowest values, if the jump is clear (> 1.4x); give indices by hand, or none.
Caveat: where no pure pixel exists (e.g. a layer of small overlapping grains), the endmember of
that region is itself a mixture, so fractions there are relative to it.

Usage
  python nmf_real.py --data "Data 1a lin" --k 6 [--nmfvae vae_nmf_1a] --out nmf_1a
Outputs in --out: fractions.npy (H, W, K), fraction_std.npy (if --nmfvae), impurity.npy, dominant.npy,
endmembers.npy (K, 64, 64), nmf_real.json, nmf_maps.png, endmembers.png
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.decomposition import NMF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nmf_mixing import endmembers, nmfvae_draws, unit_mean_fractions  # noqa: E402
from scipy.optimize import nnls  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="preprocess.py folder, linear intensities")
    ap.add_argument("--k", type=int, required=True, help="number of components")
    ap.add_argument("--q", type=float, default=0.02, help="fraction of strongest pixels used for each endmember")
    ap.add_argument("--nmfvae", default=None, help="vae.py --decoder nmf run on the same data (for the std)")
    ap.add_argument("--n-draws", type=int, default=30)
    ap.add_argument("--background", default="auto", help="auto | none | comma list of endmember indices")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    X = np.load(os.path.join(a.data, "X.npy"))
    m = np.load(os.path.join(a.data, "mask.npy"))
    c = np.load(os.path.join(a.data, "coords.npy"))
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    if meta["settings"].get("transform") not in (None, "none"):
        print("WARNING: these data were preprocessed with a transform: the linear mixing model does not hold")
    nav = tuple(meta["nav_shape"])
    Xv = np.clip(X[:, m], 0, None)
    Xv = Xv / np.maximum(Xv.mean(1, keepdims=True), 1e-12)

    nmf = NMF(a.k, init="nndsvda", max_iter=800, random_state=0)
    Wn = nmf.fit_transform(Xv)
    F0 = unit_mean_fractions(Wn, nmf.components_)
    T = endmembers(Xv, F0, a.q)
    # spot contrast of every endmember: |pattern - radial average| / mean (low = smooth diffuse background)
    cy, cx = [(v + 0.5) / meta["settings"]["bin"] - 0.5 for v in meta["centre_px"]]
    yy, xx = np.indices(m.shape); rr = np.hypot(yy - cy, xx - cx).astype(int)[m]
    def contrast(t):
        prof = np.bincount(rr, t) / np.maximum(np.bincount(rr), 1)
        return float(np.abs(t - prof[rr]).mean() / t.mean())
    spot = np.array([contrast(t) for t in T])
    if a.background == "auto":
        # sorted contrasts: the background group is everything below the largest relative jump
        # among the lowest values (there can be two, e.g. vacuum and a thick amorphous edge)
        order = np.argsort(spot); sv = spot[order]
        ratios = sv[1:] / np.maximum(sv[:-1], 1e-12)
        n_low = max(1, len(sv) // 2)
        g = int(np.argmax(ratios[:n_low]))
        bg = sorted(order[:g + 1].tolist()) if ratios[g] > 1.4 else []
    elif a.background == "none":
        bg = []
    else:
        bg = [int(v) for v in a.background.split(",")]
    cryst = [k for k in range(a.k) if k not in bg]
    print(f"spot contrast of the endmembers: {np.round(spot, 3).tolist()}; background endmember(s): {bg}")
    o = np.array([nnls(T.T, x)[0] for x in Xv])
    F = o / np.maximum(o.sum(1, keepdims=True), 1e-12)
    resid = np.mean((Xv - o @ T) ** 2, 1) / np.mean(Xv.var(0))   # misfit of the mixture, relative to the data variance

    def to_map(v, fill=np.nan):
        img = np.full(nav + v.shape[1:], fill, np.float32); img[c[:, 0], c[:, 1]] = v; return img

    Fc = F[:, cryst] / np.maximum(F[:, cryst].sum(1, keepdims=True), 1e-12)   # crystalline endmembers only
    bgf = F[:, bg].sum(1) if bg else np.zeros(len(F))
    domc = np.array(cryst)[Fc.argmax(1)]
    # where the background dominates there is no crystal to be "pure" or "mixed": left undefined (NaN)
    imp = np.where(bgf < 0.5, 1 - Fc.max(1), np.nan)
    domc = np.where(bgf < 0.5, domc, -1)
    out = dict(fractions=to_map(F), impurity=to_map(imp), dominant=to_map(domc, -1),
               background_fraction=to_map(bgf), residual=to_map(resid))
    E = np.zeros((a.k,) + m.shape, np.float32); E[:, m] = T
    np.save(os.path.join(a.out, "endmembers.npy"), E)

    std = None
    if a.nmfvae:
        name = os.path.basename(os.path.normpath(a.data))
        d = os.path.join(a.nmfvae, name) if os.path.isdir(os.path.join(a.nmfvae, name)) else a.nmfvae
        zmu = np.load(os.path.join(d, "z_mu.npy"))[c[:, 0], c[:, 1]]
        zsg = np.load(os.path.join(d, "z_sigma.npy"))[c[:, 0], c[:, 1]]
        w0, ws, Hv = nmfvae_draws(os.path.join(a.nmfvae, "model.pt"), zmu, zsg, a.n_draws)
        Hc = Hv[:, m.ravel()]; Hc = Hc / Hc.mean(1, keepdims=True)
        B = np.linalg.lstsq(T.T, Hc.T, rcond=None)[0].T
        norm = lambda w: w / np.maximum(w.sum(-1, keepdims=True), 1e-12)
        Fv = norm(np.clip(w0 @ B, 0, None)); std = norm(np.clip(ws @ B, 0, None)).std(0)
        dom = domc
        ds = np.where(dom >= 0, std[np.arange(len(dom)), np.maximum(dom, 0)], np.nan)
        out.update(fractions_nmfvae=to_map(Fv), fraction_std=to_map(std), dominant_std=to_map(ds))
    for k, v in out.items():
        np.save(os.path.join(a.out, f"{k}.npy"), v)

    summ = dict(data=os.path.abspath(a.data), k=a.k, q=a.q, background_endmembers=bg,
                spot_contrast=np.round(spot, 4).tolist(),
                share_dominant={int(k): float((domc == k).mean()) for k in range(a.k)},
                fraction_pixels_crystalline=float((bgf < 0.5).mean()),
                mean_crystal_impurity=float(np.nanmean(imp)),
                fraction_crystalline_pixels_purity_above_0_9=float(np.nanmean(imp < 0.1)),
                mean_background_fraction=float(bgf.mean()),
                endmember_correlation=np.corrcoef(T).round(3).tolist(),
                mean_relative_residual=float(resid.mean()))
    if std is not None:
        summ["nmfvae_vs_nmf_fraction_mae"] = float(np.abs(Fv - F).mean())
        ok = domc >= 0
        summ["mean_dominant_std"] = float(std[np.arange(len(F))[ok], domc[ok]].mean())
    with open(os.path.join(a.out, "nmf_real.json"), "w") as fh:
        json.dump(summ, fh, indent=2)

    # ------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    name = os.path.basename(os.path.normpath(a.data))
    fr = out["fractions"]
    nc = min(a.k, 4); nr = int(np.ceil(a.k / nc)) + 1
    fig, ax = plt.subplots(nr, nc, figsize=(4.0 * nc, 3.2 * nr), squeeze=False)
    for k in range(a.k):
        aa = ax[k // nc, k % nc]
        im = aa.imshow(fr[..., k], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        aa.set_title(f"fraction of endmember {k}", fontsize=9); fig.colorbar(im, ax=aa, shrink=0.75)
    for k in range(a.k, (nr - 1) * nc):
        ax[k // nc, k % nc].axis("off")
    last = ax[nr - 1]
    last[0].imshow(np.ma.masked_less(out["dominant"], 0), cmap="tab10", vmin=-0.5, vmax=9.5, interpolation="nearest")
    last[0].set_title("dominant crystalline endmember", fontsize=9)
    im = last[1].imshow(out["impurity"], cmap="magma", vmin=0, vmax=0.5, interpolation="nearest")
    last[1].set_title("crystal impurity (grey: background > 50%)", fontsize=9)
    last[1].set_facecolor("#c8c8c8"); fig.colorbar(im, ax=last[1], shrink=0.75)
    if std is None and nc > 2:
        im = last[2].imshow(out["background_fraction"], cmap="cividis", vmin=0, vmax=1, interpolation="nearest")
        last[2].set_title(f"fraction of background endmember {bg}", fontsize=9); fig.colorbar(im, ax=last[2], shrink=0.75)
    if std is not None and nc > 2:
        ds = out["dominant_std"]
        im = last[2].imshow(ds, cmap="viridis", vmax=np.nanpercentile(ds, 99), interpolation="nearest")
        last[2].set_title("std of the dominant fraction (NMF-VAE draws)", fontsize=9); fig.colorbar(im, ax=last[2], shrink=0.75)
    if nc > 3:
        rs = out["residual"]
        im = last[3].imshow(rs, cmap="inferno", vmax=np.nanpercentile(rs, 99), interpolation="nearest")
        last[3].set_title("misfit of the linear mixture (relative)", fontsize=9); fig.colorbar(im, ax=last[3], shrink=0.75)
    for aa in ax.ravel():
        aa.set_xticks([]); aa.set_yticks([])
    fig.suptitle(f"{name}: NMF + endmembers, K = {a.k}", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "nmf_maps.png"), dpi=105); plt.close(fig)

    fig, ax = plt.subplots(1, a.k, figsize=(2.6 * a.k, 2.9))
    for k in range(a.k):
        ax[k].imshow(np.sqrt(np.clip(E[k], 0, None)), cmap="inferno")
        tag = "background" if k in bg else f"{100 * summ['share_dominant'][k]:.0f}% of pixels"
        ax[k].set_title(f"endmember {k}\n({tag}, contrast {spot[k]:.2f})", fontsize=8)
        ax[k].set_xticks([]); ax[k].set_yticks([])
    fig.suptitle("Estimated pure patterns (sqrt intensity)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "endmembers.png"), dpi=105); plt.close(fig)
    print(json.dumps({k: v for k, v in summ.items() if k != "endmember_correlation"}, indent=1))


if __name__ == "__main__":
    main()
