"""
generalisation.py - how well does a trained model segment a sample it has never seen?

Tested on simulated data with ground truth. For every simulated set it compares several ways
of producing the segmentation (one vae.py output folder per way, each containing one
sub-folder per simulated set):

  e.g.  fold model, global GMM     encoder + GMM trained without this sample; the GMM clusters
                                   are fixed (the "old" way: a new sample must fit known clusters)
        fold encoder, per-area GMM same encoder, but the GMM is fitted on the new sample alone
        joint encoder, per-area GMM encoder that has seen the real sample the simulation was built from
        own VAE                    a VAE trained on the simulated set itself (in-sample reference)

Scores (ground truth from the generator):
  ARI grain   adjusted Rand index against the true grain map (1 = perfect, 0 = chance)
  ARI layer   the same against the true layer map
  ARI grain, oracle K   per-area GMM refitted on the saved latent codes with K = true number of
              grains (shows how much depends on choosing K)

Usage
  python generalisation.py --method "fold, global GMM=gen_1b_fold_global" \
                           --method "fold, per-area GMM=gen_1b_fold_perarea" ... \
                           --sets sim1b_00 sim1b_01 ... --out generalisation
  A method folder may also be a single-dataset vae.py run: give it as name=folder@set to use it
  only for that set (e.g. "own VAE=own_sim1b_00@sim1b_00").
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def labels_for(folder, s):
    d = os.path.join(folder, s)
    d = d if os.path.isdir(d) else folder
    p = os.path.join(d, "labels.npy")
    return (np.load(p), d) if os.path.exists(p) else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", action="append", required=True, help='"name=folder" or "name=folder@set"')
    ap.add_argument("--sets", nargs="+", required=True, help="simulated preprocess folders with ground_truth.npz")
    ap.add_argument("--oracle-k", action="store_true", help="also refit per-area GMMs with K = true number of grains")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    methods = []
    for m in a.method:
        name, spec = m.split("=", 1)
        folder, only = (spec.split("@", 1) + [None])[:2]
        methods.append((name, folder, only))

    rows = []
    for s in a.sets:
        gt = np.load(os.path.join(s, "ground_truth.npz"))
        grain, layer = gt["grain_id"].astype(int), gt["layer_map"].astype(int)
        n_grains = len(np.unique(grain))
        for name, folder, only in methods:
            if only and only != os.path.basename(os.path.normpath(s)):
                continue
            lab, d = labels_for(folder, os.path.basename(os.path.normpath(s)))
            if lab is None:
                continue
            ok = lab >= 0
            r = dict(set=os.path.basename(os.path.normpath(s)), method=name, n_grains=n_grains,
                     K=int(len(np.unique(lab[ok]))),
                     ari_grain=float(adjusted_rand_score(grain[ok], lab[ok])),
                     ari_layer=float(adjusted_rand_score(layer[ok], lab[ok])))
            if a.oracle_k and "per-area" in name:
                z = np.load(os.path.join(d, "z_mu.npy"))[ok]
                lk = GaussianMixture(n_grains, covariance_type="full", n_init=3, random_state=0,
                                     reg_covar=1e-5).fit_predict(z)
                r["ari_grain_oracle_k"] = float(adjusted_rand_score(grain[ok], lk))
            rows.append(r)

    with open(os.path.join(a.out, "generalisation.json"), "w") as fh:
        json.dump(rows, fh, indent=2)
    names = [m[0] for m in methods]
    sets = [os.path.basename(os.path.normpath(s)) for s in a.sets]

    def table(key):
        return {n: [next((r[key] for r in rows if r["set"] == s and r["method"] == n and key in r), np.nan)
                    for s in sets] for n in names}

    print(f"{'method':>34s} | ARI grain: mean (min-max) | ARI layer mean" + (" | ARI grain oracle K" if a.oracle_k else ""))
    for n in names:
        g = np.array(table("ari_grain")[n]); l = np.array(table("ari_layer")[n])
        line = f"{n:>34s} | {np.nanmean(g):.2f} ({np.nanmin(g):.2f}-{np.nanmax(g):.2f}) on {int(np.isfinite(g).sum())} sets | {np.nanmean(l):.2f}"
        if a.oracle_k:
            o = np.array(table("ari_grain_oracle_k")[n])
            line += f" | {np.nanmean(o):.2f}" if np.isfinite(o).any() else " |  -"
        print(line)

    # figure: ARI grain per set, one marker series per method
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#8a8a8a", "#2a78d6", "#1baf7a", "#d8590f", "#9b59b6"]
    fig, ax = plt.subplots(figsize=(max(7, 0.75 * len(sets) + 3), 4.2))
    x = np.arange(len(sets))
    tg = table("ari_grain")
    for j, n in enumerate(names):
        y = np.array(tg[n])
        nf = int(np.isfinite(y).sum())
        ax.plot(x[np.isfinite(y)], y[np.isfinite(y)], "o", ms=9, mec="white", mew=1.5, color=cols[j % len(cols)],
                label=f"{n}  (mean {np.nanmean(y):.2f}" + (")" if nf == len(sets) else f", {nf} set{'s' if nf > 1 else ''} only)"))
    ax.set_xticks(x); ax.set_xticklabels(sets, rotation=40, ha="right", fontsize=8)
    ax.set_ylim(-0.05, 1.0); ax.set_ylabel("ARI vs true grain map")
    ax.set_title("Segmentation of simulated samples never seen in training", fontsize=10)
    ax.grid(axis="y", alpha=0.3, lw=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "generalisation.png"), dpi=120); plt.close(fig)

    # figure: label maps of one set for every method next to the truth
    s0 = sets[0]
    cands = [(n, labels_for(f, s0)[0]) for n, f, only in methods if not only or only == s0]
    cands = [(n, l) for n, l in cands if l is not None]
    gt0 = np.load(os.path.join(a.sets[0], "ground_truth.npz"))["grain_id"]
    fig, ax = plt.subplots(1, len(cands) + 1, figsize=(3.3 * (len(cands) + 1), 4.1))
    ax[0].imshow(gt0, cmap="tab20", interpolation="nearest"); ax[0].set_title(f"{s0}: true grains", fontsize=9)
    for j, (n, l) in enumerate(cands):
        ax[j + 1].imshow(np.ma.masked_less(l, 0), cmap="tab20", interpolation="nearest")
        r = next(r for r in rows if r["set"] == s0 and r["method"] == n)
        ax[j + 1].set_title(f"{n}\nARI {r['ari_grain']:.2f}", fontsize=8)
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(a.out, f"maps_{s0}.png"), dpi=110); plt.close(fig)
    print(f"written {a.out}/generalisation.json, generalisation.png, maps_{s0}.png")


if __name__ == "__main__":
    main()
