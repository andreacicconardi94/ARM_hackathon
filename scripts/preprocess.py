#!/usr/bin/env python
"""
preprocess.py - 4D-STEM preprocessing for segmentation / clustering.

Every step is configurable and, where possible, detected automatically from the data,
so the same script works on other datasets (other areas, other detectors, other
alignment states). Whatever is detected is written to meta.json: check it.

Pipeline
  1. Lazy load (HyperSpy / RosettaSciIO for any supported format: .hspy, .app5, .mib,
     .emd, .blo, ...; plain h5py fallback for .hspy/.h5 if HyperSpy is not installed).
  2. Statistics on a sample (a few patterns per scan row): mean pattern, fraction of
     zeros per detector pixel, direct-beam centre, bright-field disk radius,
     per-row centre-of-mass (COM) deviation.
  3. Bad scan rows: rows at the start/end of the scan whose COM jumps (scan settling).
  4. Detector mask: dead/zero pixels, hot pixels, outer radius, direct beam.
  5. Optional per-pattern recentring (integer shift on the direct-beam COM), for data
     that are NOT already aligned.
  6. Masked binning (mean over valid pixels), intensity transform (log / power / none:
     use none for NMF mixing fractions, because a mixture of crystals is a SUM of intensities),
     per-pattern normalisation.
  7. Outputs in --out:
       X.npy        (N, h, w) float32  preprocessed patterns, one per kept scan position
       coords.npy   (N, 2) int32       (row, col) of each pattern in the ORIGINAL scan grid
       mask.npy     (h, w) bool        valid pixels of the binned pattern
       maps.npz     virtual BF / ADF / total counts / COM maps on the full scan grid
       meta.json    every parameter actually used + calibration + what was detected
       quicklook.png (if matplotlib is available)

Usage
  python preprocess.py 1a_aligned.hspy --out prep_1a
  python preprocess.py data.hspy --out prep --bin 2 --transform pow --power 0.25
  python preprocess.py big.hspy --out prep --max-seconds 150   (repeat the same command until it
                                                                says "done": each call resumes)
  python preprocess.py data.hspy --out prep --drop-rows 0,1,2 --r-bf 10 --recenter com
  python preprocess.py data.hspy --out prep --config my_settings.json   (same keys as the options)

Loading the result (e.g. for the VAE):
  from preprocess import load_preprocessed, to_map
  X, coords, mask, meta = load_preprocessed("prep_1a")
  label_map = to_map(labels, coords, meta["nav_shape"])     # back onto the scan grid
"""
import argparse
import json
import os
import sys
import time

import numpy as np

DEFAULTS = dict(
    bin=4,                 # binning factor on the detector (1 = none)
    transform="log",       # log | pow | none
    power=0.25,            # exponent for transform=pow
    norm="mean",           # mean | l2 | none  (per pattern, over valid pixels, after transform)
    r_bf="auto",           # direct-beam mask radius in detector px (full resolution), or "auto" / 0 to keep the beam
    bf_margin=1.5,         # auto r_bf = edge of the BF disk + this margin (px)
    r_max="auto",          # outer radius of the valid detector area (px), or "auto"
    dead_frac=0.9,         # a pixel that is zero in more than this fraction of patterns is dead
    hot_factor=20.0,       # a pixel brighter than hot_factor x the local median of the mean pattern is hot
    drop_rows="auto",      # "auto" | "none" | comma list, e.g. "0,1,2"
    row_com_thr=3.0,       # auto drop: median COM deviation of the row (px) above this
    row_bad_frac=0.25,     # auto drop: or this fraction of the row's patterns deviates by > 3*row_com_thr
    recenter="none",       # none | com   (integer recentring of each pattern on its direct-beam COM)
    sample_per_row=8,      # patterns per scan row used for the statistics
    edge_rows=5,           # first/last rows read completely to look for scan-settling artefacts
    row_int_jump=1.5,      # auto drop: edge row whose bright-field intensity jumps by this factor vs the next rows
    chunk=32,              # patterns processed at once (lower it if memory is short)
    sat=None,              # report how many pixels reach this value (e.g. 4000 for a 12-bit Merlin)
    seed=0,
    center_to=None,        # e.g. "128,128": shift every pattern by the same integer offset so that the
                           # direct beam lands there (makes different datasets directly comparable)
    max_seconds=0.0,       # stop after this many seconds and save progress; running the same command
                           # again resumes (for machines that kill long jobs). 0 = no limit
)


# ----------------------------------------------------------------------------- loading
def open_dataset(path):
    """Return dict(shape, axes, get_row, get_pattern, backend, extra_meta).
    axes: list (array order) of dict(name, scale, offset, units, size)."""
    try:
        import hyperspy.api as hs  # noqa: F401
        s = hs.load(path, lazy=True)
        if isinstance(s, list):
            s = max((x for x in s if x.data.ndim == 4), key=lambda x: x.data.size)
        if s.data.ndim != 4:
            raise ValueError(f"expected a 4D dataset, got shape {s.data.shape}")
        axs = sorted(s.axes_manager._axes, key=lambda a: a.index_in_array)
        axes = [dict(name=str(a.name), scale=float(getattr(a, "scale", 1.0)),
                     offset=float(getattr(a, "offset", 0.0)), units=str(a.units), size=int(a.size))
                for a in axs]
        data = s.data

        def get(idx):
            x = data[idx]
            return np.asarray(x.compute() if hasattr(x, "compute") else x)

        extra = {}
        try:
            extra["original_filename"] = s.metadata.General.get_item("original_filename")
        except Exception:
            pass
        class _Row:
            def __init__(self, r): self.r = r
            def __getitem__(self, sl): return get((self.r, sl))
        return dict(shape=tuple(data.shape), axes=axes, get_row=lambda r: _Row(r),
                    get_pattern=lambda r, c: get((r, c)), backend="hyperspy", extra_meta=extra)
    except ImportError:
        pass

    if not path.lower().endswith((".hspy", ".h5", ".hdf5")):
        sys.exit("HyperSpy is not installed: only .hspy/.h5 can be read (pip install hyperspy).")
    import h5py
    f = h5py.File(path, "r")
    found = []
    f.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Dataset) and o.ndim == 4 else None)
    if not found:
        sys.exit("no 4D dataset in the file")
    dname = max(found, key=lambda n: f[n].size)
    d = f[dname]
    grp = f[dname.rsplit("/", 1)[0]] if "/" in dname else f
    axes = []
    for i in range(4):
        a = dict(grp[f"axis-{i}"].attrs) if f"axis-{i}" in grp else {}
        dec = lambda v: v.decode() if isinstance(v, bytes) else v
        axes.append(dict(name=str(dec(a.get("name", f"axis{i}"))), scale=float(a.get("scale", 1.0)),
                         offset=float(a.get("offset", 0.0)), units=str(dec(a.get("units", ""))),
                         size=int(d.shape[i])))
    class _Row:
        def __init__(self, r): self.r = r
        def __getitem__(self, sl): return d[self.r, sl]
    return dict(shape=tuple(d.shape), axes=axes, get_row=lambda r: _Row(r),
                get_pattern=lambda r, c: d[r, c], backend="h5py", extra_meta={"dataset": dname})


# ----------------------------------------------------------------------------- helpers
def median3(img):
    p = np.pad(img, 1, mode="edge")
    st = [p[i:i + img.shape[0], j:j + img.shape[1]] for i in range(3) for j in range(3)]
    return np.median(np.stack(st), axis=0)


def radial_profile(img, cy, cx, valid):
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - cy, xx - cx).astype(int)
    s = np.bincount(r[valid], img[valid], minlength=r.max() + 1)
    n = np.bincount(r[valid], minlength=r.max() + 1)
    return s / np.maximum(n, 1), n


def masked_bin(P, valid, b):
    """P: (..., H, W); mean over valid pixels inside each b x b block."""
    if b == 1:
        return P * valid, valid.copy()
    H, W = valid.shape
    h, w = H // b, W // b
    P = P[..., :h * b, :w * b] * valid[:h * b, :w * b]
    cnt = valid[:h * b, :w * b].reshape(h, b, w, b).sum((1, 3))
    S = P.reshape(*P.shape[:-2], h, b, w, b).sum((-3, -1))
    out = np.where(cnt > 0, S / np.maximum(cnt, 1), 0.0)
    return out, cnt >= (b * b) / 2


def parse_rows(v, nrows):
    if v in (None, "none", ""):
        return []
    if isinstance(v, (list, tuple)):
        return sorted(int(x) % nrows for x in v)
    return sorted(int(x) % nrows for x in str(v).split(","))


# ----------------------------------------------------------------------------- main steps
def collect_stats(ds, cfg, log):
    """Mean pattern and zero-fraction from a sample: `sample_per_row` patterns per row, and
    ALL patterns of the first/last `edge_rows` rows (where scan-settling artefacts live).
    Keeps only per-pattern summaries, never the patterns themselves (low memory)."""
    ny, nx, H, W = ds["shape"]
    rng = np.random.default_rng(cfg["seed"])
    k = min(cfg["sample_per_row"], nx)
    e = int(cfg["edge_rows"])
    S = np.zeros((H, W)); Z = np.zeros((H, W)); n = 0
    plan = {}
    for r in range(ny):
        if r < e or r >= ny - e:
            plan[r] = np.arange(nx)
        else:
            plan[r] = np.sort(rng.choice(nx, k, replace=False))
    for r, cols in plan.items():
        if len(cols) == nx:
            R = np.clip(np.asarray(ds["get_row"](r)[:], dtype=np.float32), 0, None)
            for p in R:
                S += p; Z += (p == 0); n += 1
            del R
        else:
            for c in cols:
                p = np.clip(np.asarray(ds["get_pattern"](r, int(c)), dtype=np.float32), 0, None)
                S += p; Z += (p == 0); n += 1
    log(f"statistics on {n} patterns ({k} per row, all patterns in the first/last {e} rows)")
    return S / n, Z / n, plan


def row_summaries(ds, plan, cy, cx, r_bf):
    """Per sampled pattern: direct-beam COM deviation and bright-field intensity."""
    ny, nx, H, W = ds["shape"]
    yy, xx = np.indices((H, W), dtype=np.float32)
    near = (np.hypot(yy - cy, xx - cx) < max(2 * r_bf, 10)).astype(np.float32)
    bf = (np.hypot(yy - cy, xx - cx) < max(r_bf, 3)).astype(np.float32)
    dev, vbf = {}, {}
    for r, cols in plan.items():
        if len(cols) == nx:
            R = np.clip(np.asarray(ds["get_row"](r)[:], dtype=np.float32), 0, None)
        else:
            R = np.stack([np.clip(np.asarray(ds["get_pattern"](r, int(c)), dtype=np.float32), 0, None) for c in cols])
        w = R * near
        s = np.maximum(w.sum((1, 2)), 1e-12)
        y = (w * yy).sum((1, 2)) / s; x = (w * xx).sum((1, 2)) / s
        dev[r] = np.hypot(y - cy, x - cx)
        vbf[r] = (R * bf).sum((1, 2))
        del R, w
    return dev, vbf


def find_centre(mean, valid):
    m = np.where(valid, mean, 0)
    sm = sum(np.roll(np.roll(m, i, 0), j, 1) for i in range(-2, 3) for j in range(-2, 3))
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    yy, xx = np.indices(m.shape)
    w = (np.hypot(yy - cy, xx - cx) < 6) * m
    return float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())


def com_near(p, cy, cx, r):
    yy, xx = np.indices(p.shape)
    w = p * (np.hypot(yy - cy, xx - cx) < r)
    s = w.sum()
    if s <= 0:
        return np.nan, np.nan
    return (w * yy).sum() / s, (w * xx).sum() / s


def run(path, cfg):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)
    os.makedirs(cfg["out"], exist_ok=True)
    ds = open_dataset(path)
    ny, nx, H, W = ds["shape"]
    log(f"{os.path.basename(path)}: scan {ny}x{nx}, detector {H}x{W}, backend {ds['backend']}")

    # --- resume support: the setup (statistics, masks, bad rows) and the progress of the full
    # pass are saved in <out>/_resume.npz; a run with the same input continues from there
    rpath = os.path.join(cfg["out"], "_resume.npz")
    state = None
    if os.path.exists(rpath) and os.path.exists(os.path.join(cfg["out"], "X.npy")):
        z = np.load(rpath, allow_pickle=False)
        st = json.loads(str(z["state_json"]))
        same = st["input"] == os.path.abspath(path) and st["cfg"] == {k: v for k, v in cfg.items() if k != "max_seconds"}
        if same:
            state = st
            mean, dead, hot = z["mean"], z["dead"], z["hot"]
            prog = {k: z[k] for k in ("coords", "vbf", "adf", "total", "com_y", "com_x")}
            log(f"resuming: {st['rows_done']}/{len(st['keep_rows'])} scan rows already done")
        else:
            log("found _resume.npz from a different input/settings: starting from scratch")
    if state is not None:
        valid = ~dead & ~hot
        cy, cx, shift = state["cy"], state["cx"], tuple(state["shift"])
        r_bf, r_max, drop, com_spread = state["r_bf"], state["r_max"], state["drop"], state["com_spread"]
        yy, xx = np.indices((H, W))
        rr = np.hypot(yy - cy, xx - cx)
        det_valid = valid & (rr < r_max) & (rr >= r_bf)
    if state is None:
        # --- 2. statistics
        mean, frac0, plan = collect_stats(ds, cfg, log)
        dead = frac0 > cfg["dead_frac"]
        hot = mean > cfg["hot_factor"] * np.maximum(median3(mean), 1e-12)
        hot &= ~dead
        valid = ~dead & ~hot
        cy, cx = find_centre(mean, valid)
        log(f"direct beam centre (y, x) = ({cy:.2f}, {cx:.2f}); dead px {int(dead.sum())}, hot px {int(hot.sum())}")
        shift = (0, 0)
        if cfg.get("center_to"):
            ty, tx = [float(v) for v in str(cfg["center_to"]).split(",")]
            shift = (int(round(ty - cy)), int(round(tx - cx)))
            if shift != (0, 0):
                # the same integer shift for every pattern; masks and statistics move with the data
                mean = np.roll(mean, shift, axis=(0, 1)); frac0 = np.roll(frac0, shift, axis=(0, 1))
                dead = np.roll(dead, shift, axis=(0, 1)); hot = np.roll(hot, shift, axis=(0, 1))
                # pixels wrapped around the edge are not real data
                wrap = np.zeros((H, W), bool)
                if shift[0] > 0: wrap[:shift[0]] = True
                if shift[0] < 0: wrap[shift[0]:] = True
                if shift[1] > 0: wrap[:, :shift[1]] = True
                if shift[1] < 0: wrap[:, shift[1]:] = True
                dead |= wrap
                valid = ~dead & ~hot
                cy, cx = cy + shift[0], cx + shift[1]
                log(f"all patterns shifted by {shift} px: beam now at ({cy:.2f}, {cx:.2f})")

        prof, cnt = radial_profile(mean, cy, cx, valid)
        yy, xx = np.indices((H, W))
        rr = np.hypot(yy - cy, xx - cx)

        # bright-field disk edge: first radius where the profile falls to 10% of (peak - background)
        r_bf = cfg["r_bf"]
        if r_bf == "auto":
            bg = np.median(prof[min(20, len(prof) - 1):min(60, len(prof))])
            thr = bg + 0.1 * (prof[0] - bg)
            edge = int(np.argmax(prof < thr))
            r_bf = edge + cfg["bf_margin"]
        r_bf = float(r_bf)

        # outer radius: largest r where (almost) every ring pixel is valid
        r_max = cfg["r_max"]
        if r_max == "auto":
            ring_valid = np.bincount(rr.astype(int)[valid], minlength=int(rr.max()) + 1)
            ring_all = np.bincount(rr.astype(int).ravel(), minlength=int(rr.max()) + 1)
            ok = ring_valid / np.maximum(ring_all, 1) >= 0.97
            r_max = int(np.argmin(ok[1:]) + 1) if not ok[1:].all() else int(rr.max())
        r_max = float(r_max)
        det_valid = valid & (rr < r_max) & (rr >= r_bf)
        log(f"r_bf = {r_bf:.1f} px, r_max = {r_max:.1f} px, valid detector px = {int(det_valid.sum())}/{H * W}")

        # --- 3. bad rows at the start/end of the scan: COM jumps or a row-wide intensity jump
        devd, vbfd = row_summaries(ds, plan, cy - shift[0], cx - shift[1], r_bf)
        dev = np.array([np.median(devd[r]) for r in range(ny)])
        badfrac = np.array([np.mean(devd[r] > 3 * cfg["row_com_thr"]) for r in range(ny)])
        rowvbf = np.array([np.median(vbfd[r]) for r in range(ny)])
        com_spread = float(np.median(dev))

        def jump(r, step):
            ref = [rowvbf[q] for q in range(r + step, r + 4 * step, step) if 0 <= q < ny]
            if not ref:
                return False
            ratio = rowvbf[r] / max(np.median(ref), 1e-12)
            return ratio > cfg["row_int_jump"] or ratio < 1 / cfg["row_int_jump"]

        if cfg["drop_rows"] == "auto":
            bad_start = lambda r: dev[r] > cfg["row_com_thr"] or badfrac[r] > cfg["row_bad_frac"] or jump(r, +1)
            bad_end = lambda r: dev[r] > cfg["row_com_thr"] or badfrac[r] > cfg["row_bad_frac"] or jump(r, -1)
            e = int(cfg["edge_rows"])
            last_bad = max([r for r in range(e) if bad_start(r)], default=-1)
            drop = list(range(last_bad + 1))            # everything up to the last bad edge row
            first_bad = min([r for r in range(ny - e, ny) if bad_end(r)], default=ny)
            drop += list(range(first_bad, ny))
            interior = [int(r) for r in range(e, ny - e) if dev[r] > cfg["row_com_thr"]]
            if interior:
                log(f"WARNING: rows inside the scan have a moving direct beam but are kept: {interior}")
        else:
            drop = parse_rows(cfg["drop_rows"], ny)
        drop = sorted(set(drop))
        log(f"dropped scan rows: {drop if drop else 'none'}; median COM deviation {com_spread:.2f} px")
        if com_spread > 2 and cfg["recenter"] == "none":
            log("WARNING: the direct beam moves by > 2 px: the data look NOT aligned. "
                "Use --recenter com, or align first (e.g. pyxem center_direct_beam).")

    # --- 4-6. full pass
    keep_rows = [r for r in range(ny) if r not in drop]
    b = int(cfg["bin"])
    hb, wb = H // b, W // b
    N = len(keep_rows) * nx
    if state is None:
        X = np.lib.format.open_memmap(os.path.join(cfg["out"], "X.npy"), mode="w+", dtype=np.float32,
                                      shape=(N, hb, wb))
        coords = np.zeros((N, 2), np.int32)
        maps = {k: np.full((ny, nx), np.nan, np.float32) for k in ["vbf", "adf", "total", "com_y", "com_x"]}
        n_sat, i, rows_done = 0, 0, 0
        state = dict(input=os.path.abspath(path), cfg={k: v for k, v in cfg.items() if k != "max_seconds"},
                     cy=float(cy), cx=float(cx), shift=[int(v) for v in shift], r_bf=float(r_bf),
                     r_max=float(r_max), drop=[int(r) for r in drop], com_spread=float(com_spread),
                     keep_rows=[int(r) for r in keep_rows])
    else:
        X = np.load(os.path.join(cfg["out"], "X.npy"), mmap_mode="r+")
        coords = prog["coords"].copy()
        maps = {k: prog[k].copy() for k in ["vbf", "adf", "total", "com_y", "com_x"]}
        n_sat, rows_done = int(state["n_sat"]), int(state["rows_done"])
        i = rows_done * nx

    def save_progress():
        X.flush()
        state.update(rows_done=rows_done, n_sat=n_sat)
        tmp = rpath + ".tmp.npz"
        np.savez(tmp, state_json=json.dumps(state), mean=mean, dead=dead, hot=hot, coords=coords, **maps)
        os.replace(tmp, rpath)

    bf_disk = valid & (rr < r_bf)
    bmask = None
    yy32, xx32 = yy.astype(np.float32), xx.astype(np.float32)
    near = (rr < max(2 * r_bf, 10)).astype(np.float32)
    validf, bff, adff = valid.astype(np.float32), bf_disk.astype(np.float32), det_valid.astype(np.float32)
    ch = int(cfg["chunk"])
    budget = float(cfg.get("max_seconds") or 0)
    if rows_done == 0:
        save_progress()
    for r in keep_rows[rows_done:]:
        if budget and time.time() - t0 > budget:
            save_progress()
            log(f"time budget reached after {rows_done}/{len(keep_rows)} rows: "
                f"run the same command again to continue")
            sys.exit(3)
        Rrow = ds["get_row"](r)
        for c0 in range(0, nx, ch):
            c1 = min(c0 + ch, nx)
            R = np.clip(np.asarray(Rrow[c0:c1], dtype=np.float32), 0, None)  # (m, H, W)
            if shift != (0, 0):
                R = np.roll(R, shift, axis=(1, 2))
            if cfg["sat"] is not None:
                n_sat += int((R >= float(cfg["sat"])).sum())
            w = R * near
            s = np.maximum(w.sum((1, 2)), 1e-12)
            py = (w * yy32).sum((1, 2)) / s
            px = (w * xx32).sum((1, 2)) / s
            del w
            maps["com_y"][r, c0:c1], maps["com_x"][r, c0:c1] = py, px
            maps["total"][r, c0:c1] = (R * validf).sum((1, 2))
            maps["vbf"][r, c0:c1] = (R * bff).sum((1, 2))
            maps["adf"][r, c0:c1] = (R * adff).sum((1, 2))
            if cfg["recenter"] == "com":
                for j in range(c1 - c0):
                    dy, dx = int(round(cy - py[j])), int(round(cx - px[j]))
                    if dy or dx:
                        R[j] = np.roll(R[j], (dy, dx), axis=(0, 1))
            Rb, bmask = masked_bin(R, det_valid, b)
            Rb = Rb.astype(np.float32)
            if cfg["transform"] == "log":
                Rb = np.log1p(Rb)
            elif cfg["transform"] == "pow":
                Rb = Rb ** float(cfg["power"])
            Rb = Rb * bmask
            if cfg["norm"] == "mean":
                Rb = Rb / np.maximum(Rb.sum((1, 2), keepdims=True) / bmask.sum(), 1e-12)
            elif cfg["norm"] == "l2":
                Rb = Rb / np.maximum(np.sqrt((Rb ** 2).sum((1, 2), keepdims=True)), 1e-12)
            X[i:i + (c1 - c0)] = Rb
            coords[i:i + (c1 - c0), 0] = r
            coords[i:i + (c1 - c0), 1] = np.arange(c0, c1)
            i += c1 - c0
            del R, Rb
        del Rrow
        rows_done += 1
        if budget and rows_done % 5 == 0:
            save_progress()
    X.flush()
    log(f"wrote X.npy {X.shape} float32 ({X.nbytes / 1e6:.0f} MB)")

    np.save(os.path.join(cfg["out"], "coords.npy"), coords)
    if bmask is None:      # resumed with nothing left to do
        bmask = masked_bin(np.zeros((1, H, W), np.float32), det_valid, b)[1]
    np.save(os.path.join(cfg["out"], "mask.npy"), bmask)
    np.savez(os.path.join(cfg["out"], "maps.npz"), **maps, mean_pattern=mean.astype(np.float32),
             detector_valid=det_valid)

    # calibration (fixes inconsistent offsets in the source: k = 0 at the direct beam)
    ax = ds["axes"]
    ks_y, ks_x = ax[2]["scale"], ax[3]["scale"]
    meta = dict(
        source=os.path.abspath(path), backend=ds["backend"], **ds["extra_meta"],
        nav_shape=[ny, nx], detector_shape=[H, W], binned_shape=[hb, wb], n_patterns=int(N),
        kept_rows=keep_rows, dropped_rows=drop,
        centre_px=[cy, cx], r_bf_px=r_bf, r_max_px=r_max, applied_shift_px=list(shift),
        dead_pixels=int(dead.sum()), hot_pixels=int(hot.sum()),
        valid_detector_px=int(det_valid.sum()), valid_binned_px=int(bmask.sum()),
        median_com_deviation_px=com_spread,
        n_pixels_at_or_above_sat=n_sat if cfg["sat"] is not None else None,
        real_space=dict(scale_y=ax[0]["scale"], scale_x=ax[1]["scale"], units=ax[0]["units"]),
        reciprocal_space=dict(
            units=ax[2]["units"],
            full=dict(scale_y=ks_y, scale_x=ks_x, offset_y=-cy * ks_y, offset_x=-cx * ks_x),
            binned=dict(scale_y=ks_y * b, scale_x=ks_x * b,
                        offset_y=ks_y * (0.5 * b - 0.5 - cy), offset_x=ks_x * (0.5 * b - 0.5 - cx)),
            source_offsets=[ax[2]["offset"], ax[3]["offset"]]),
        settings={k: v for k, v in cfg.items() if k != "out"},
        runtime_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(cfg["out"], "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    log("wrote coords.npy, mask.npy, maps.npz, meta.json")
    if os.path.exists(rpath):
        try:
            os.remove(rpath)
        except OSError:      # some synced/mounted folders do not allow deleting: harmless leftover
            log("note: could not delete _resume.npz (it is only a progress file)")
    quicklook(cfg["out"], mean, det_valid, maps, cy, cx, r_bf, r_max, X, bmask)
    log("done")
    return meta


def quicklook(out, mean, det_valid, maps, cy, cx, r_bf, r_max, X, bmask):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 5, figsize=(19, 4))
    ax[0].imshow(np.log1p(mean), cmap="inferno")
    ax[0].contour(det_valid, levels=[0.5], colors="cyan", linewidths=0.7)
    ax[0].set_title("mean pattern (log) + valid area")
    for a, k in zip(ax[1:3], ["vbf", "adf"]):
        a.imshow(maps[k], cmap="gray"); a.set_title(f"virtual {k.upper()}")
    dev = np.hypot(maps["com_y"] - cy, maps["com_x"] - cx)
    im = ax[3].imshow(dev, cmap="magma", vmax=np.nanpercentile(dev, 99))
    ax[3].set_title("COM deviation (px)"); fig.colorbar(im, ax=ax[3], shrink=0.8)
    ax[4].imshow(X[len(X) // 2], cmap="inferno"); ax[4].set_title("one preprocessed pattern")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(out, "quicklook.png"), dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- for the team
def load_preprocessed(folder, mmap=True):
    """X (N,h,w) float32, coords (N,2) [row,col], mask (h,w) bool, meta dict."""
    X = np.load(os.path.join(folder, "X.npy"), mmap_mode="r" if mmap else None)
    coords = np.load(os.path.join(folder, "coords.npy"))
    mask = np.load(os.path.join(folder, "mask.npy"))
    with open(os.path.join(folder, "meta.json")) as fh:
        meta = json.load(fh)
    return X, coords, mask, meta


def to_map(values, coords, nav_shape, fill=np.nan):
    """Put per-pattern values (N,) or (N, k) back onto the scan grid (ny, nx[, k])."""
    values = np.asarray(values)
    out = np.full(tuple(nav_shape) + values.shape[1:], fill,
                  dtype=float if np.isnan(fill) else values.dtype)
    out[coords[:, 0], coords[:, 1]] = values
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="JSON with any of the options below (command line wins)")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), dest=k, default=None,
                        type=(float if isinstance(v, float) else int if isinstance(v, int) and not isinstance(v, bool) else str))
    a = vars(ap.parse_args())
    cfg = dict(DEFAULTS)
    if a.get("config"):
        with open(a["config"]) as fh:
            cfg.update(json.load(fh))
    cfg.update({k: v for k, v in a.items() if k in DEFAULTS and v is not None})
    cfg["out"] = a["out"]
    for k in ("r_bf", "r_max"):
        if cfg[k] not in ("auto", None):
            cfg[k] = float(cfg[k])
    if cfg["r_bf"] in (0, 0.0):
        cfg["r_bf"] = 0.0
    run(a["input"], cfg)


if __name__ == "__main__":
    main()
