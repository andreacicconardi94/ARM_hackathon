"""
compare_runs.py - leave-one-area-out check of vae.py models trained on several datasets.

For every dataset (area) A there is:
  * the joint model, trained on all areas (A included);
  * a fold model, trained on all areas except A (A is only encoded).
Questions answered
  1. Generalisation: is A reconstructed as well when it was never seen in training?
     (held-out reconstruction error / reconstruction error when A was in training; ~1 = good)
  2. Stability: does the fold model segment A like the joint model does?
     (adjusted Rand index and NMI between the two label maps of A; 1 = identical partition)
  3. Shared clusters: in the joint model, which clusters are found in more than one area?
     (a cluster used in several areas is a structure the model recognises across samples)

Usage
  python compare_runs.py --joint vae_abc --folds data1a=vae_loo_a data1b=vae_loo_b data1c=vae_loo_c \
                         --out compare_abc
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def area_dir(run, area):
    d = os.path.join(run, area)
    return d if os.path.isdir(d) else run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint", required=True, help="vae.py output folder trained on all areas")
    ap.add_argument("--folds", nargs="+", required=True, help="<held-out area>=<vae.py output folder>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    J = json.load(open(os.path.join(a.joint, "results.json")))
    areas = list(J["per_dataset"])
    folds = dict(f.split("=", 1) for f in a.folds)

    rows = {}
    for area, fdir in folds.items():
        F = json.load(open(os.path.join(fdir, "results.json")))
        if F["per_dataset"][area]["used_for_training"]:
            raise SystemExit(f"{fdir}: {area} was used for training, it is not a held-out fold")
        lj = np.load(os.path.join(area_dir(a.joint, area), "labels.npy"))
        lf = np.load(os.path.join(area_dir(fdir, area), "labels.npy"))
        ok = (lj >= 0) & (lf >= 0)
        others = [o for o in areas if o != area]
        rows[area] = dict(
            recon_error_joint=J["per_dataset"][area]["mean_recon_error"],
            recon_error_heldout=F["per_dataset"][area]["mean_recon_error"],
            # same fold model, areas it was trained on: separates "unseen area" from "smaller training set"
            recon_error_fold_trained_areas=float(np.mean([F["per_dataset"][o]["mean_recon_error"] for o in others])),
            recon_error_joint_other_areas=float(np.mean([J["per_dataset"][o]["mean_recon_error"] for o in others])),
            sigma_joint=J["per_dataset"][area]["mean_sigma"], sigma_heldout=F["per_dataset"][area]["mean_sigma"],
            entropy_joint=J["per_dataset"][area]["mean_entropy"], entropy_heldout=F["per_dataset"][area]["mean_entropy"],
            ari_fold_vs_joint=float(adjusted_rand_score(lj[ok], lf[ok])),
            nmi_fold_vs_joint=float(normalized_mutual_info_score(lj[ok], lf[ok])),
        )
        r = rows[area]
        # ratio of ratios: held-out area relative to the areas the fold model did see,
        # normalised by the same ratio in the joint model
        r["generalisation_ratio"] = (r["recon_error_heldout"] / r["recon_error_fold_trained_areas"]) / \
                                    (r["recon_error_joint"] / r["recon_error_joint_other_areas"])

    K = J["K"]
    share = np.array([[J["per_dataset"][ar]["cluster_share"][str(k)] for k in range(K)] for ar in areas])
    shared = {int(k): [ar for i, ar in enumerate(areas) if share[i, k] >= 0.02] for k in range(K)}
    summary = dict(joint=os.path.abspath(a.joint), folds={k: os.path.abspath(v) for k, v in folds.items()},
                   per_area=rows, K=K, cluster_share=dict(areas=areas, share=share.round(4).tolist()),
                   clusters_in_several_areas={k: v for k, v in shared.items() if len(v) > 1})
    with open(os.path.join(a.out, "compare.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"{'area':>8s} {'err joint':>10s} {'err held-out':>12s} {'gen. ratio':>10s} {'ARI':>6s} {'NMI':>6s}")
    for ar, r in rows.items():
        print(f"{ar:>8s} {r['recon_error_joint']:10.4f} {r['recon_error_heldout']:12.4f} "
              f"{r['generalisation_ratio']:10.2f} {r['ari_fold_vs_joint']:6.3f} {r['nmi_fold_vs_joint']:6.3f}")
    print("clusters (joint model) present in >= 2 areas (share >= 2%):",
          {k: v for k, v in shared.items() if len(v) > 1})

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20" if K > 10 else "tab10")
    lim = 20 if K > 10 else 10
    n = len(rows)
    fig, ax = plt.subplots(2, n, figsize=(4.6 * n, 7.6), squeeze=False)
    for j, (ar, fdir) in enumerate(folds.items()):
        for i, (run, tag) in enumerate([(a.joint, "joint model (area in training)"),
                                        (fdir, "fold model (area held out)")]):
            lab = np.load(os.path.join(area_dir(run, ar), "labels.npy"))
            ax[i, j].imshow(np.ma.masked_less(lab, 0), cmap=cmap, vmin=-0.5, vmax=lim - 0.5, interpolation="nearest")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, j].set_title(f"{ar}: {tag}", fontsize=9)
        ax[1, j].set_xlabel(f"ARI vs joint {rows[ar]['ari_fold_vs_joint']:.2f}   "
                            f"NMI {rows[ar]['nmi_fold_vs_joint']:.2f}", fontsize=9)
    fig.suptitle("Leave-one-area-out: segmentation of each area with and without it in training\n"
                 "(cluster colours are independent between models; ARI/NMI compare the partitions)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "loo_labels.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw=dict(width_ratios=[1, 1.6]))
    x = np.arange(n); w = 0.36
    # errors are compared WITHIN each model (each model scales its input with its own training
    # statistics, so absolute errors of different models are not in the same units)
    ax[0].bar(x - w / 2, [rows[r]["recon_error_joint"] / rows[r]["recon_error_joint_other_areas"] for r in rows],
              w, color="#2a78d6", label="joint model: area in training")
    ax[0].bar(x + w / 2, [rows[r]["recon_error_heldout"] / rows[r]["recon_error_fold_trained_areas"] for r in rows],
              w, color="#d8590f", label="fold model: area held out")
    ax[0].axhline(1, c="#8a8a8a", lw=1, ls=":")
    ax[0].set_xticks(x); ax[0].set_xticklabels(list(rows))
    ax[0].set_ylabel("error on this area / error on the other areas")
    ax[0].set_title("Generalisation to an unseen area", fontsize=10); ax[0].legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax[0].spines[s].set_visible(False)
    im = ax[1].imshow(share, cmap="Blues", vmin=0, aspect="auto")
    ax[1].set_yticks(range(len(areas))); ax[1].set_yticklabels(areas)
    ax[1].set_xticks(range(K)); ax[1].set_xlabel("cluster (joint model)")
    for i in range(len(areas)):
        for k in range(K):
            if share[i, k] >= 0.02:
                ax[1].text(k, i, f"{100 * share[i, k]:.0f}", ha="center", va="center", fontsize=7,
                           color="white" if share[i, k] > 0.6 * share.max() else "black")
    ax[1].set_title("Share of each area's pixels in each cluster (%)", fontsize=10)
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "loo_summary.png"), dpi=110); plt.close(fig)
    print(f"written {a.out}/compare.json, loo_labels.png, loo_summary.png")


if __name__ == "__main__":
    main()
