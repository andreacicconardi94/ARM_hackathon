#!/usr/bin/env python
"""
eval.py - one common evaluation for every segmentation method (baseline NMF, VAE+GMM, NMF-VAE),
against a reference: the exact ground truth of a simulated dataset, or manual masks on real data.

What it measures
  1. Segmentation  - ARI, NMI, homogeneity, completeness (permutation-invariant: cluster numbers
                     do not need to match), accuracy after matching clusters to reference regions
                     (one-to-one, Hungarian; and many-to-one, majority), mean IoU.
                     Computed on all pixels and on "pure" pixels only (weight_A >= 0.95).
  2. Boundaries    - boundary precision / recall / F1 with a tolerance of `tol` pixels.
  3. Uncertainty   - for every uncertainty map given (entropy, impurity, dominant_std, sigma, ...):
                       * Spearman correlation with the true mixing (GT mix_entropy)
                       * AUROC for finding mixed pixels (GT boundary_map)
                       * AUROC for finding wrongly labelled pixels
                       * risk-coverage: accuracy on the most certain q% of the pixels
  4. Fractions     - if fractions.npy exists (NMF-VAE): max fraction vs GT weight_A.
  5. Artefacts     - if the GT has artefacts: AUROC of each map for finding them.

Reference
  --gt  file.hspy              simulated data: reads original_metadata/ground_truth (h5py, no data load)
  --gt  ground_truth.npz       the same arrays exported to npz
  --gt  ref.npy                a single label map (e.g. manual masks on real data): only parts 1-2 run
  --level grain | layer        compare with grain_id (fine) or layer_map (coarse)

Prediction
  --pred folder                output folder of vae.py (or any folder with label/uncertainty .npy maps)
  --label labels_smooth.npy    which label map to evaluate (e.g. dominant.npy for the NMF-VAE)
  --uncert a.npy b.npy ...     uncertainty maps (2D, or 3D -> mean over the last axis, e.g. z_sigma.npy)

Usage
  python eval.py --gt "Simulated Data/sb2se3_00_lamella_standard.hspy" --pred "VAE Synth 00" \
                 --label dominant.npy --uncert dominant_std.npy impurity.npy entropy.npy z_sigma.npy \
                 --name nmf-vae --out "Eval Synth 00"
  Every run appends one line to <out>/summary.csv, so methods end up in one table.
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import (adjusted_rand_score, homogeneity_completeness_v_measure,
                             normalized_mutual_info_score, roc_auc_score)


# ----------------------------------------------------------------------------- loading
def load_gt(path):
    if path.endswith((".hspy", ".h5", ".hdf5")):
        import h5py
        f = h5py.File(path, "r")
        grp = None
        f.visit(lambda n: None)
        for name in f["Experiments"]:
            cand = f"Experiments/{name}/original_metadata/ground_truth"
            if cand in f:
                grp = f[cand]
        if grp is None:
            raise SystemExit("no original_metadata/ground_truth in " + path)
        return {k: grp[k][()] for k in grp}
    if path.endswith(".npz"):
        return dict(np.load(path))
    return {"grain_id": np.load(path)}                       # a single reference label map


def load_map(folder, name):
    a = np.load(os.path.join(folder, name))
    return a.mean(-1) if a.ndim == 3 else a


# ----------------------------------------------------------------------------- metrics
def contingency(pred, ref):
    pu, pi = np.unique(pred, return_inverse=True)
    ru, ri = np.unique(ref, return_inverse=True)
    C = np.zeros((len(pu), len(ru)), np.int64)
    np.add.at(C, (pi, ri), 1)
    return C, pi, ri


def segmentation_scores(pred, ref):
    h, c, v = homogeneity_completeness_v_measure(ref, pred)
    C, pi, ri = contingency(pred, ref)
    r, k = linear_sum_assignment(-C)                         # one-to-one matching
    acc_11 = C[r, k].sum() / len(pred)
    major = C.argmax(1)                                      # many-to-one: each cluster -> its majority region
    correct = major[pi] == ri
    inter = C[r, k]
    union = C.sum(1)[r] + C.sum(0)[k] - inter
    iou = np.zeros(C.shape[1]); iou[k] = inter / np.maximum(union, 1)   # unmatched regions keep IoU = 0
    return dict(ARI=adjusted_rand_score(ref, pred), NMI=normalized_mutual_info_score(ref, pred),
                homogeneity=h, completeness=c, V=v, acc_one_to_one=acc_11,
                acc_majority=float(correct.mean()), mean_IoU=float(iou.mean()),
                n_pred=int(C.shape[0]), n_ref=int(C.shape[1])), correct


def boundary(lab):
    b = np.zeros(lab.shape, bool)
    b[:-1] |= lab[:-1] != lab[1:]; b[1:] |= lab[:-1] != lab[1:]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]; b[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    return b


def boundary_f1(pred, ref, valid, tol):
    bp, br = boundary(pred) & valid, boundary(ref) & valid
    if bp.sum() == 0 or br.sum() == 0:
        return dict(boundary_precision=0.0, boundary_recall=0.0, boundary_F1=0.0)
    d_to_ref = distance_transform_edt(~br)
    d_to_pred = distance_transform_edt(~bp)
    prec = float((d_to_ref[bp] <= tol).mean())
    rec = float((d_to_pred[br] <= tol).mean())
    return dict(boundary_precision=prec, boundary_recall=rec,
                boundary_F1=2 * prec * rec / max(prec + rec, 1e-12))


def auroc(score, target):
    target = np.asarray(target, bool)
    if target.all() or (~target).all():
        return float("nan")
    return float(roc_auc_score(target, score))


def risk_coverage(u, correct, qs=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    order = np.argsort(u)                                   # most certain first
    out = {}
    for q in qs:
        n = max(1, int(round(q * len(u))))
        out[f"{int(q * 100)}%"] = float(correct[order[:n]].mean())
    return out


# ----------------------------------------------------------------------------- main
def run(a):
    os.makedirs(a.out, exist_ok=True)
    G = load_gt(a.gt)
    ref_full = G["layer_map"] if a.level == "layer" else G.get("grain_id", G.get("idx_A"))
    pred_full = load_map(a.pred, a.label).astype(int)
    if pred_full.shape != ref_full.shape:
        raise SystemExit(f"shape mismatch: prediction {pred_full.shape} vs reference {ref_full.shape}")

    valid = (pred_full >= 0) & (ref_full >= 0)
    if "artefact_map" in G and not a.keep_artefacts:
        valid &= G["artefact_map"] == 0                     # artefacts are scored separately
    pure = valid & (G["weight_A"] >= 0.95) if "weight_A" in G else valid

    res = dict(name=a.name, gt=os.path.basename(a.gt), level=a.level, label_map=a.label,
               n_valid=int(valid.sum()))
    seg_all, correct = segmentation_scores(pred_full[valid], ref_full[valid])
    seg_pure, _ = segmentation_scores(pred_full[pure], ref_full[pure])
    res["segmentation_all"] = seg_all
    res["segmentation_pure"] = seg_pure
    res["boundaries"] = boundary_f1(pred_full, ref_full, valid, a.tol)

    correct_map = np.zeros(ref_full.shape, bool); correct_map[valid] = correct

    # uncertainty
    res["uncertainty"] = {}
    mixed = G["boundary_map"].astype(bool) if "boundary_map" in G else (G["weight_A"] < 0.95 if "weight_A" in G else None)
    for name in a.uncert:
        u = load_map(a.pred, name)
        uv = u[valid]
        r = dict(AUROC_errors=auroc(uv, ~correct), risk_coverage=risk_coverage(uv, correct))
        if mixed is not None:
            r["AUROC_mixed"] = auroc(uv, mixed[valid])
        if "mix_entropy" in G:
            r["spearman_mix_entropy"] = float(spearmanr(uv, G["mix_entropy"][valid]).correlation)
        if "artefact_map" in G and (G["artefact_map"] > 0).any():
            ok = (pred_full >= 0)
            r["AUROC_artefacts"] = auroc(u[ok], G["artefact_map"][ok] > 0)
        res["uncertainty"][name] = r

    # fractions (NMF-VAE)
    fpath = os.path.join(a.pred, "fractions.npy")
    if os.path.exists(fpath) and "weight_A" in G:
        fmax = np.load(fpath).max(-1)
        sel = valid & np.isin(G["layer_map"], a.fraction_layers)
        res["fractions"] = dict(
            layers=a.fraction_layers,
            spearman_fmax_vs_weightA=float(spearmanr(fmax[sel], G["weight_A"][sel]).correlation),
            MAE_fmax_vs_weightA=float(np.abs(fmax[sel] - G["weight_A"][sel]).mean()))

    with open(os.path.join(a.out, f"metrics_{a.name}.json"), "w") as fh:
        json.dump(res, fh, indent=2)

    # one line per run in a shared table
    row = dict(name=a.name, gt=res["gt"], level=a.level, label=a.label,
               ARI=seg_all["ARI"], NMI=seg_all["NMI"], homog=seg_all["homogeneity"],
               compl=seg_all["completeness"], acc_major=seg_all["acc_majority"],
               ARI_pure=seg_pure["ARI"], boundary_F1=res["boundaries"]["boundary_F1"],
               n_clusters=seg_all["n_pred"], n_regions=seg_all["n_ref"])
    for name, r in res["uncertainty"].items():
        row[f"AUROCmix[{name}]"] = r.get("AUROC_mixed", float("nan"))
        row[f"AUROCerr[{name}]"] = r["AUROC_errors"]
    csv_path = os.path.join(a.out, "summary.csv")
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    figure(a, G, ref_full, pred_full, valid, correct_map, res)
    print(json.dumps({k: res[k] for k in ["segmentation_all", "boundaries"]}, indent=1))
    for name, r in res["uncertainty"].items():
        print(f"{name:20s} AUROC mixed {r.get('AUROC_mixed', float('nan')):.3f} | AUROC errors {r['AUROC_errors']:.3f}"
              f" | spearman mix {r.get('spearman_mix_entropy', float('nan')):.3f} | acc@50% {r['risk_coverage']['50%']:.3f}")
    if "fractions" in res:
        print("fractions:", res["fractions"])
    return res


def figure(a, G, ref, pred, valid, correct_map, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_u = len(a.uncert)
    fig, ax = plt.subplots(2, max(4, n_u + 1), figsize=(3.6 * max(4, n_u + 1), 7.4), squeeze=False)
    for x in ax.ravel(): x.set_xticks([]); x.set_yticks([])
    ax[0, 0].imshow(ref, cmap="tab20", interpolation="nearest"); ax[0, 0].set_title(f"Reference ({a.level})", fontsize=9)
    ax[0, 1].imshow(np.ma.masked_less(pred, 0), cmap="tab20", interpolation="nearest")
    ax[0, 1].set_title(f"{a.name}: {a.label}", fontsize=9)
    err = np.where(valid, (~correct_map).astype(float), np.nan)
    ax[0, 2].imshow(err, cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
    ax[0, 2].set_title(f"Errors (majority mapping)  acc {res['segmentation_all']['acc_majority']:.2f}", fontsize=9)
    if "mix_entropy" in G:
        ax[0, 3].imshow(G["mix_entropy"], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax[0, 3].set_title("True mixing (GT)", fontsize=9)
    for j, name in enumerate(a.uncert):
        u = load_map(a.pred, name)
        ax[1, j].imshow(u, cmap="magma", interpolation="nearest",
                        vmax=np.nanpercentile(u, 99))
        r = res["uncertainty"][name]
        ax[1, j].set_title(f"{name}\nAUROC mix {r.get('AUROC_mixed', float('nan')):.2f}  err {r['AUROC_errors']:.2f}", fontsize=8.5)
    a_rc = ax[1, n_u] if n_u < ax.shape[1] else None
    if a_rc is not None:
        a_rc.set_xticks(range(6)); a_rc.set_yticks(np.linspace(0, 1, 6))
        for name, r in res["uncertainty"].items():
            ks = list(r["risk_coverage"].keys()); a_rc.plot(range(len(ks)), list(r["risk_coverage"].values()), "o-", label=name)
        a_rc.set_xticklabels(list(res["uncertainty"][a.uncert[0]]["risk_coverage"].keys()) if a.uncert else [], fontsize=7)
        a_rc.set_title("Accuracy on the most confident pixels", fontsize=9); a_rc.legend(fontsize=6, frameon=False)
        a_rc.set_xlabel("coverage", fontsize=8)
    for j in range(n_u + 1, ax.shape[1]):
        ax[1, j].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"eval_{a.name}.png"), dpi=105); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--label", default="labels_smooth.npy")
    ap.add_argument("--uncert", nargs="*", default=[])
    ap.add_argument("--name", default="method")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--level", choices=["grain", "layer"], default="grain")
    ap.add_argument("--tol", type=float, default=1.0, help="boundary tolerance (pixels)")
    ap.add_argument("--fraction-layers", type=int, nargs="*", default=[2],
                    help="GT layers where fractions are compared with weight_A (default: large grains)")
    ap.add_argument("--keep-artefacts", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
