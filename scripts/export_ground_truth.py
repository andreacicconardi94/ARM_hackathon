#!/usr/bin/env python
"""
export_ground_truth.py - copy the ground truth of a simulated .hspy file into a preprocess.py folder.

Both generators used in this project (Generation_fixed.py and the 02_v4 generator of the
'synth' benchmark) store the truth in original_metadata/ground_truth of the .hspy file.
This writes every array found there to <folder>/ground_truth.npz, the format read by eval.py,
calibrate.py, generalisation.py and nmf_mixing.py. The data cube itself is not loaded.

Simulated data must be preprocessed with --drop-rows none, so that the scan grid of the
patterns stays aligned pixel by pixel with the ground-truth maps.

Usage
  python export_ground_truth.py sim.hspy prep_sim
"""
import sys

import h5py
import numpy as np


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python export_ground_truth.py <simulated .hspy> <preprocess.py output folder>")
    src, out = sys.argv[1], sys.argv[2]
    with h5py.File(src, "r") as h:
        found = []
        h.visit(lambda k: found.append(k) if k.endswith("original_metadata/ground_truth") else None)
        if not found:
            sys.exit(f"{src}: no original_metadata/ground_truth group")
        g = h[found[0]]
        gt = {k: np.asarray(g[k]) for k in g.keys() if isinstance(g[k], h5py.Dataset)}
    np.savez(f"{out}/ground_truth.npz", **gt)
    print(f"{out}/ground_truth.npz: {', '.join(f'{k} {v.shape}' for k, v in gt.items())}")


if __name__ == "__main__":
    main()
