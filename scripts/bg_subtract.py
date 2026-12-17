#!/usr/bin/env python
"""
bg_subtract.py - remove the diffuse background from a preprocess.py output, keeping only
the Bragg spots. For every pattern, the radial (azimuthal) mean profile around the direct
beam is computed on the valid pixels and subtracted; negative values are set to 0.

Why: the diffuse background (thickness, inelastic scattering, amorphous halo) carries most
of the intensity but says nothing about which grain a pattern belongs to. NMF and the NMF
decoder of vae.py split intensity, so with the background in, the "fractions" follow the
background instead of the grains. After subtraction, the components are spot sets of
individual grains and the fractions become grain memberships.
Note: this is a quick way to get grain-like components on log data. For physical mixing
fractions (how much of each crystal is in a pixel) use linear data (preprocess.py
--transform none) and nmf_real.py, which keeps the background as its own endmember instead.

Usage
  python bg_subtract.py "Dati 1a" "Dati 1a spots"
The output folder has the same files as preprocess.py (X.npy, coords.npy, mask.npy,
maps.npz, meta.json), so vae.py and eval scripts read it unchanged.
"""
import json
import os
import shutil
import sys

import numpy as np


def radial_subtract(X, mask, centre_binned, chunk=2048):
    yy, xx = np.indices(mask.shape)
    r = np.hypot(yy - centre_binned[0], xx - centre_binned[1]).astype(int)
    rv = r[mask]
    nb = rv.max() + 1
    cnt = np.maximum(np.bincount(rv, minlength=nb), 1)
    out = np.zeros(X.shape, np.float32)
    for i in range(0, len(X), chunk):
        D = np.asarray(X[i:i + chunk], np.float64)[:, mask]
        prof = np.stack([np.bincount(rv, weights=d, minlength=nb) for d in D]) / cnt
        o = np.zeros((len(D),) + mask.shape, np.float32)
        o[:, mask] = np.clip(D - prof[:, rv], 0, None)
        out[i:i + chunk] = o
    return out


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    X = np.load(os.path.join(src, "X.npy"), mmap_mode="r")
    mask = np.load(os.path.join(src, "mask.npy"))
    with open(os.path.join(src, "meta.json")) as fh:
        meta = json.load(fh)
    cy, cx = meta["centre_px"]
    b = meta["detector_shape"][0] // meta["binned_shape"][0]
    centre_b = ((cy + 0.5) / b - 0.5, (cx + 0.5) / b - 0.5)       # direct beam in binned pixels
    Xs = radial_subtract(X, mask, centre_b)
    np.save(os.path.join(dst, "X.npy"), Xs)
    for f in ["coords.npy", "mask.npy", "maps.npz", "quicklook.png"]:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    meta["background_subtraction"] = "per-pattern radial mean subtracted (bg_subtract.py), clipped at 0"
    meta["source_preprocessed"] = os.path.abspath(src)
    with open(os.path.join(dst, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"{dst}: X {Xs.shape}, mean {Xs.mean():.4f}, beam (binned px) {centre_b[0]:.2f}, {centre_b[1]:.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python bg_subtract.py <preprocess output folder> <new folder>")
    main(sys.argv[1], sys.argv[2])
