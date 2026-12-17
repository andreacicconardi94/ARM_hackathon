"""
calibrate.py - turn the uncertainty signals of vae.py into a calibrated probability that a
pixel's cluster label is correct, learned on synthetic data with ground truth.

Idea
  vae.py gives, for every scan position, several "how unsure am I" signals (GMM probability,
  GMM entropy, encoder sigma, reconstruction error). None of them is a probability you can
  trust: a GMM probability of 0.99 does not mean "right 99% of the time". On synthetic data we
  know the truth, so we can learn the mapping

        signals  ->  P(label is correct)

  and check on a synthetic set NOT used for fitting that the numbers mean what they say
  (reliability diagram, expected calibration error). The fitted mapping is then applied to the
  real data. It transfers only as far as the synthetic data resemble the real ones: the
  reliability plot on the held-out synthetic set is the evidence, not a guarantee.

What "correct" means
  Clusters have no names, so each cluster is mapped to the ground-truth region it overlaps most
  (majority mapping, as in eval.py). A pixel is correct if its own true region is the one its
  cluster was mapped to. This is computed per dataset.

Calibrators (all fitted on the --fit sets, evaluated on the --test sets)
  raw        the largest GMM probability, used as it is (the uncalibrated baseline)
  isotonic   isotonic regression of correctness on the largest GMM probability
  logistic   logistic regression on several features:
               largest GMM probability, normalised GMM entropy,
               local disagreement (fraction of the 8 neighbours with a different label),
               encoder sigma and reconstruction error as within-dataset percentile ranks
               (ranks make them comparable between datasets with different noise levels)

Usage
  python calibrate.py --fit vae_s00:synth00/ground_truth.npz vae_s01:synth01/ground_truth.npz \
                      --test vae_s03:synth03/ground_truth.npz \
                      --apply vae_abc/data1a vae_abc/data1b vae_abc/data1c --out calib
  Each --fit/--test item is <vae.py output folder>:<ground truth .npz or .hspy>.
  Each --apply folder gets p_correct.npy (and p_correct.png); a summary is written to --out.
"""
import argparse
import json
import os

import numpy as np
from scipy.ndimage import generic_filter
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEATURES = ["max_prob", "entropy", "disagreement", "sigma_rank", "recon_rank"]


# ---------------------------------------------------------------------------- inputs
def load_gt(path, level="grain"):
    """Ground-truth region map from a .npz (as written for prep_xx) or a generator .hspy."""
    if path.endswith(".npz"):
        z = np.load(path)
        gt = {k: z[k] for k in z.files}
    else:
        import h5py
        with h5py.File(path, "r") as h:
            found = []
            h.visit(lambda k: found.append(k) if k.endswith("original_metadata/ground_truth") else None)
            g = h[found[0]]
            gt = {k: np.asarray(g[k]) for k in g.keys() if isinstance(g[k], h5py.Dataset)}
    key = "grain_id" if level == "grain" else "layer_map"
    reg = gt.get(key, gt.get("idx_A")).astype(int)
    art = gt.get("artefact_map", np.zeros_like(reg))
    return reg, art > 0


def disagreement(labels):
    """Fraction of the 8 neighbours whose label differs from the centre (NaN-free, -1 = invalid)."""
    lab = labels.astype(float)

    def f(v):
        c = v[4]
        if c < 0:
            return np.nan
        nb = np.delete(v, 4)
        nb = nb[nb >= 0]
        return np.mean(nb != c) if len(nb) else np.nan

    return generic_filter(lab, f, size=3, mode="constant", cval=-1)


def pct_rank(x):
    """Within-dataset percentile rank in [0, 1] (NaN stays NaN)."""
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    r = np.argsort(np.argsort(x[ok]))
    out[ok] = (r + 0.5) / ok.sum()
    return out


def features(folder):
    """Feature maps (H, W, F) and labels from one vae.py output folder."""
    lab = np.load(os.path.join(folder, "labels.npy"))
    probs = np.load(os.path.join(folder, "probs.npy"))
    ent = np.load(os.path.join(folder, "entropy.npy"))
    sig = np.nanmean(np.load(os.path.join(folder, "z_sigma.npy")), -1)
    rec = np.load(os.path.join(folder, "recon_error.npy"))
    F = np.stack([np.nanmax(probs, -1), ent, disagreement(lab), pct_rank(sig), pct_rank(rec)], -1)
    return F, lab


def correctness(lab, reg, ignore):
    """1 where the pixel's region equals the majority region of its cluster (majority mapping)."""
    ok = (lab >= 0) & ~ignore
    corr = np.zeros(lab.shape, float)
    for k in np.unique(lab[ok]):
        m = ok & (lab == k)
        vals, cnt = np.unique(reg[m], return_counts=True)
        corr[m] = (reg[m] == vals[np.argmax(cnt)])
    return corr, ok


def gather(items, level):
    Xs, ys, names = [], [], []
    for it in items:
        folder, gtp = it.rsplit(":", 1)
        F, lab = features(folder)
        reg, art = load_gt(gtp, level)
        if reg.shape != lab.shape:
            raise SystemExit(f"{folder}: label map {lab.shape} != ground truth {reg.shape} "
                             "(preprocess synthetic data with --drop-rows none)")
        y, ok = correctness(lab, reg, art)
        ok &= np.isfinite(F).all(-1)
        Xs.append(F[ok]); ys.append(y[ok]); names.append(os.path.basename(os.path.normpath(folder)))
    return Xs, ys, names


# ---------------------------------------------------------------------------- metrics
def ece(p, y, n_bins=15):
    """Expected calibration error: mean |accuracy - confidence| over equal-width bins, weighted."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability(p, y, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = bins == b
        if m.sum() >= 5:
            conf.append(p[m].mean()); acc.append(y[m].mean()); cnt.append(int(m.sum()))
    return np.array(conf), np.array(acc), np.array(cnt), edges


def scores(p, y):
    return dict(ece=ece(p, y), brier=float(np.mean((p - y) ** 2)),
                auroc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None,
                mean_confidence=float(p.mean()), accuracy=float(y.mean()))


# ---------------------------------------------------------------------------- calibrators
class Calibrators:
    def fit(self, X, y):
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(X[:, 0], y)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.lr = LogisticRegression(C=1.0, max_iter=1000).fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, X):
        return dict(raw=np.clip(X[:, 0], 0, 1),
                    isotonic=self.iso.predict(X[:, 0]),
                    logistic=self.lr.predict_proba((X - self.mu) / self.sd)[:, 1])

    def to_json(self):
        return dict(features=FEATURES, logistic_coef_standardised=self.lr.coef_[0].round(4).tolist(),
                    logistic_intercept=float(self.lr.intercept_[0]),
                    isotonic_knots=dict(x=self.iso.X_thresholds_.round(4).tolist(),
                                        y=self.iso.y_thresholds_.round(4).tolist()))


# ---------------------------------------------------------------------------- figures
COLORS = {"raw": "#8a8a8a", "isotonic": "#2a78d6", "logistic": "#d8590f"}


def fig_reliability(path, preds, y, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    a = ax[0]
    a.plot([0, 1], [0, 1], ls=":", c="#b5b5b5", lw=1)
    for name, p in preds.items():
        c, acc, n, _ = reliability(p, y)
        a.plot(c, acc, "o-", c=COLORS[name], lw=2, ms=8, mec="white", mew=1.5,
               label=f"{name}  (ECE {ece(p, y):.3f})")
    a.set_xlim(0, 1); a.set_ylim(0, 1.02)
    a.set_xlabel("predicted probability of a correct label"); a.set_ylabel("observed fraction correct")
    a.set_title(title, fontsize=10); a.legend(frameon=False, fontsize=8, loc="upper left")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.grid(alpha=0.25, lw=0.6)
    a = ax[1]
    for name, p in preds.items():
        o = np.argsort(-p)
        cov = np.arange(1, len(o) + 1) / len(o)
        acc = np.cumsum(y[o]) / np.arange(1, len(o) + 1)
        a.plot(cov, acc, c=COLORS[name], lw=2, label=name)
    a.set_xlim(0.1, 1); a.set_xlabel("coverage (fraction of pixels kept, most confident first)")
    a.set_ylabel("accuracy of the kept pixels"); a.set_title("Risk-coverage on the test set", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.grid(alpha=0.25, lw=0.6)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def fig_map(path, pmap, lab, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = int(lab.max()) + 1
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    ax[0].imshow(np.ma.masked_less(lab, 0), cmap="tab20" if K > 10 else "tab10", interpolation="nearest",
                 vmin=-0.5, vmax=(20 if K > 10 else 10) - 0.5)
    ax[0].set_title(f"{name}: VAE + GMM clusters", fontsize=10)
    im = ax[1].imshow(pmap, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax[1].set_title("Calibrated P(label correct)  [learned on synthetic data]", fontsize=10)
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", nargs="+", required=True, help="<vae output folder>:<ground truth> used to fit")
    ap.add_argument("--test", nargs="+", required=True, help="<vae output folder>:<ground truth> held out")
    ap.add_argument("--apply", nargs="*", default=[], help="vae.py output folders (real data) to map")
    ap.add_argument("--method", default="logistic", choices=["raw", "isotonic", "logistic"],
                    help="calibrator used for --apply")
    ap.add_argument("--level", default="grain", choices=["grain", "layer"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    Xf, yf, nf = gather(a.fit, a.level)
    Xt, yt, nt = gather(a.test, a.level)
    X, y = np.concatenate(Xf), np.concatenate(yf)
    cal = Calibrators().fit(X, y)
    res = dict(fit_sets=nf, test_sets=nt, level=a.level, n_fit=int(len(y)), calibrators=cal.to_json(),
               fit_scores={k: scores(v, y) for k, v in cal.predict(X).items()}, test_scores={})
    for name, Xi, yi in zip(nt, Xt, yt):
        preds = cal.predict(Xi)
        res["test_scores"][name] = {k: scores(v, yi) for k, v in preds.items()}
        fig_reliability(os.path.join(a.out, f"reliability_{name}.png"), preds, yi,
                        f"Calibration on held-out synthetic set {name} (fitted on {', '.join(nf)})")

    # rotation over all labelled sets: fit on all but one, test on that one (robustness check)
    allX, ally, alln = Xf + Xt, yf + yt, nf + nt
    if len(alln) >= 3:
        res["leave_one_set_out"] = {}
        for i, n in enumerate(alln):
            c = Calibrators().fit(np.concatenate([x for j, x in enumerate(allX) if j != i]),
                                  np.concatenate([v for j, v in enumerate(ally) if j != i]))
            res["leave_one_set_out"][n] = {k: scores(v, ally[i]) for k, v in c.predict(allX[i]).items()}

    for folder in a.apply:
        F, lab = features(folder)
        ok = np.isfinite(F).all(-1)
        pmap = np.full(lab.shape, np.nan, np.float32)
        pmap[ok] = cal.predict(F[ok])[a.method]
        np.save(os.path.join(folder, "p_correct.npy"), pmap)
        name = os.path.basename(os.path.normpath(folder))
        fig_map(os.path.join(folder, "p_correct.png"), pmap, lab, name)
        res.setdefault("applied", {})[name] = dict(
            folder=os.path.abspath(folder), method=a.method, mean_p_correct=float(np.nanmean(pmap)),
            fraction_above_0_9=float(np.nanmean(pmap[ok] > 0.9)), fraction_below_0_5=float(np.nanmean(pmap[ok] < 0.5)))

    with open(os.path.join(a.out, "calibration.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"{'set':>14s} {'method':>9s}  {'ECE':>6s} {'Brier':>6s} {'AUROC':>6s} {'conf':>6s} {'acc':>6s}")
    for n, d in res["test_scores"].items():
        for k, s in d.items():
            print(f"{n:>14s} {k:>9s}  {s['ece']:6.3f} {s['brier']:6.3f} {s['auroc'] or 0:6.3f} "
                  f"{s['mean_confidence']:6.3f} {s['accuracy']:6.3f}")
    for n, d in res.get("applied", {}).items():
        print(f"applied to {n}: mean P(correct) {d['mean_p_correct']:.3f}, >0.9 on {100 * d['fraction_above_0_9']:.0f}% of pixels")
    print(f"written {a.out}/calibration.json")


if __name__ == "__main__":
    main()
