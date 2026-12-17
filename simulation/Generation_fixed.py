"""
Generation_fixed.py - semi-synthetic 4D-STEM generator (written by a team member; fixes marked FIX).

Builds 64x64 scans of an Sb2Se3 lamella from REAL diffraction patterns (templates taken from
regions of interest of a real dataset, ROIS below): Voronoi grains with random in-plane rotations,
columnar top layer, interface, amorphous region, optional inclusions; smooth (erf) mixing at the
boundaries; Poisson + readout noise; optional artefacts (shifted pattern, hot spikes, low dose).
The ground truth (grain_id, idx_A/idx_B, weight_A, layer_map, mix_entropy, boundary_map, ...)
is stored in original_metadata/ground_truth of every .hspy file.

FIX list: real saturation (4095), dead/zero pixels from the zero-fraction of the real patterns,
templates inpainted with their radial profile before rotation, rotation about the direct beam,
narrower boundaries, grain_id and boundary_map added to the ground truth.

Usage
  python Generation_fixed.py <real dataset .hspy> [output folder]
"""
import json
import os
import numpy as np
import dask
import dask.array as da
import matplotlib.pyplot as plt
import hyperspy.api as hs
from scipy.ndimage import gaussian_filter, affine_transform, shift as ndi_shift
from scipy.special import erf

# --- FIX (detector): a real 12-bit Merlin saturates at 4095 counts
SATURATION = 4095.0
# --- FIX (detector): a pixel that is zero in more than this fraction of the real patterns is
# NOT part of the diffraction signal (dead square, zeroed corners/edges after alignment)
DEAD_FRAC = 0.5

ROIS = {
    "top_columnar_1":   (6, 19, 25, 30),
    "top_columnar_2":   (6, 19, 53, 58),
    "top_columnar_3":   (6, 19, 91, 96),
    "interface_band":   (22, 26, 20, 105),
    "grain_left":       (34, 52, 1, 5),
    "grain_center":     (45, 85, 25, 65),
    "grain_right":      (45, 85, 96, 122),
    "amorphous_bottom": (108, 128, 96, 122),
}



def get_or_build_template_cache(
    hspy_path, cache_path="sb2se3_templates_cache.npz", rois=ROIS, max_patterns=40, seed=42
):
    if os.path.exists(cache_path):
        print(f"Loading hspy from cache: {cache_path}")
        data = np.load(cache_path)
        meta = json.loads(str(data["meta_json"].item()))
        if meta.get("mask_version") != 2:
            raise RuntimeError(f"{cache_path} was built by the old version (wrong mask, templates not "
                               "inpainted): delete it and run again with the real .hspy path.")
        templates = {name: data[f"tpl_{i}"] for i, name in enumerate(meta["tpl_names"])}
        return (
            templates,
            data["valid_mask"].astype(bool),
            float(meta["gain"]),
            float(meta["readout_sigma"]),
            meta["axes_info"],
            tuple(meta["centre"]),
        )

    rng = np.random.default_rng(seed)
    sig = hs.load(hspy_path, lazy=True)
    H, W, Ky, Kx = sig.data.shape

    axes_info = [
        {"name": ax.name, "scale": float(ax.scale), "offset": float(ax.offset), "units": str(ax.units)}
        for ax in sig.axes_manager._axes
    ]

    mean_dp = np.zeros((Ky, Kx), dtype=np.float64)
    zero_count = np.zeros((Ky, Kx), dtype=np.float64)
    for y in range(H):
        row = np.asarray(sig.data[y].compute(), dtype=np.float64)
        mean_dp += row.sum(axis=0)
        zero_count += (row <= 0).sum(axis=0)
    mean_dp /= (H * W)
    # FIX: the old mask (mean_dp > 1e-6 * p95) kept almost every pixel, because the dead square
    # and the corners are not exactly zero in EVERY aligned pattern. It must be defined by how
    # often a pixel is zero: this is the FIXED mask of the real detector.
    valid_mask = (zero_count / (H * W)) < DEAD_FRAC
    centre = beam_centre(mean_dp, valid_mask)
    print(f"detector mask: {int((~valid_mask).sum())} invalid px; beam centre (y, x) = ({centre[0]:.2f}, {centre[1]:.2f})")

    # Estimating noise from amorphous region
    ay1, ay2, ax1, ax2 = rois["amorphous_bottom"]
    am_flat = np.asarray(sig.data[ay1:ay2, ax1:ax2].compute(), dtype=np.float64).reshape(-1, Ky, Kx)
    mu = am_flat.mean(axis=0)[valid_mask]
    var = am_flat.var(axis=0, ddof=1)[valid_mask]

    lo, hi = np.percentile(mu, [15, 95])
    sel = (mu >= lo) & (mu <= hi) & (mu > 0) & (var > 0)
    if np.any(sel):
        gain, var0 = np.polyfit(mu[sel], var[sel], 1)
        if gain <= 0:
            gain = float(np.median(var[sel] / mu[sel]))
        gain = float(max(gain, 1e-12))
        readout_sigma = float(np.sqrt(max(var0, 0.0)))
    else:
        gain, readout_sigma = 1.0, 0.0

    templates = {}
    for name, (y1, y2, x1, x2) in rois.items():
        flat = np.asarray(sig.data[y1:y2, x1:x2].compute(), dtype=np.float64).reshape(-1, Ky, Kx)
        n_sel = min(max_patterns, flat.shape[0])
        chosen = rng.choice(flat.shape[0], size=n_sel, replace=False)
        tpl = np.clip(flat[chosen].mean(axis=0), 0.0, None)
        # FIX: fill the dead square / corners of the template with the template's own radial
        # profile, so that rotating the template does not move a black square around
        tpl = inpaint_radial(tpl, valid_mask, centre)
        templates[name] = tpl.astype(np.float32)

    tpl_names = list(templates.keys())
    meta = {
        "tpl_names": tpl_names,
        "gain": gain,
        "readout_sigma": readout_sigma,
        "axes_info": axes_info,
        "centre": [float(centre[0]), float(centre[1])],
        "mask_version": 2,
    }
    save_dict = {
        "valid_mask": valid_mask,
        "meta_json": np.array(json.dumps(meta)),
    }
    for i, name in enumerate(tpl_names):
        save_dict[f"tpl_{i}"] = templates[name]

    np.savez_compressed(cache_path, **save_dict)
    print(f"gain={gain:.4g}, readout_sigma={readout_sigma:.4g}")
    return templates, valid_mask, gain, readout_sigma, axes_info, centre

def beam_centre(mean_dp, valid_mask):
    """Direct-beam centre (y, x) from the mean pattern: brightest region, then centre of mass."""
    m = np.where(valid_mask, mean_dp, 0.0)
    sm = gaussian_filter(m, 2.0)
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    yy, xx = np.indices(m.shape)
    w = m * (np.hypot(yy - cy, xx - cx) < 6)
    return float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())


def inpaint_radial(dp, valid_mask, centre):
    """FIX: replace invalid detector pixels with the radial (azimuthal) average of the
    pattern at the same distance from the beam. Beyond the last valid radius the last
    value is repeated. Spots hidden by the dead square are lost (they are unknown anyway)."""
    yy, xx = np.indices(dp.shape)
    r = np.hypot(yy - centre[0], xx - centre[1]).astype(int)
    good = valid_mask
    s_ = np.bincount(r[good], dp[good], minlength=r.max() + 1)
    n_ = np.bincount(r[good], minlength=r.max() + 1)
    prof = s_ / np.maximum(n_, 1)
    last = int(r[good].max())
    prof[last + 1:] = prof[last]
    empty = (n_ == 0) & (np.arange(len(prof)) <= last)        # radii with no valid pixel: interpolate
    if empty.any():
        ok = ~empty & (np.arange(len(prof)) <= last)
        prof[empty] = np.interp(np.where(empty)[0], np.where(ok)[0], prof[ok])
    out = dp.copy()
    out[~good] = prof[r[~good]]
    return out


def rotate_centered_dp(dp, angle_deg, centre):
    """FIX: rotate an (inpainted) pattern about the DIRECT BEAM, not about the array centre
    (127.5, 127.5): otherwise the beam moves by ~0.5-1 px in a rotation-dependent way.
    No detector masking here: the fixed real mask is applied once, on the final pattern."""
    if abs(angle_deg) < 1e-3:
        return dp.astype(np.float32).copy()
    th = np.deg2rad(angle_deg)
    c, s_ = np.cos(th), np.sin(th)
    R = np.array([[c, -s_], [s_, c]])                  # output (y, x) -> input (y, x)
    ctr = np.asarray(centre, dtype=np.float64)
    out = affine_transform(dp, R, offset=ctr - R @ ctr, order=1, mode="nearest")
    return np.clip(out, 0.0, None).astype(np.float32)


def generalized_voronoi(
    H, W, n_seeds,
    y_scale=1.0,
    angle_deg=0.0,
    warp_amp=0.0,
    warp_sigma=10.0,
    size_spread=0.0,
    rng=None,
):
    """
    Vonroi/Laguerre 2D with curved boundaries (domain warping), tilt and variable dimensions.
    Return g1, g2 and distance perpendicular in real pixel
    """
    rng = rng or np.random.default_rng()
    if n_seeds <= 1:
        g1 = np.zeros((H, W), dtype=np.int32)
        return g1, g1.copy(), np.full((H, W), 1e6, dtype=np.float32)

    yy, xx = np.mgrid[0:H, 0:W]
    yy = yy.astype(np.float64)
    xx = xx.astype(np.float64)

    if warp_amp > 0:
        wy = gaussian_filter(rng.normal(0, 1, (H, W)), sigma=warp_sigma)
        wx = gaussian_filter(rng.normal(0, 1, (H, W)), sigma=warp_sigma)
        safe_amp = min(float(warp_amp), 0.55 * float(warp_sigma))
        wy = safe_amp * wy / (wy.std() + 1e-12)
        wx = safe_amp * wx / (wx.std() + 1e-12)
        dwy_dy, dwy_dx = np.gradient(wy)
        dwx_dy, dwx_dx = np.gradient(wx)
    else:
        wy = np.zeros((H, W), dtype=np.float64)
        wx = np.zeros((H, W), dtype=np.float64)
        dwy_dy = dwy_dx = dwx_dy = dwx_dx = wy

    y_w, x_w = yy + wy, xx + wx

    # Rotation and anisotropic scale to avoid deformations
    sy = float(y_scale)
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    yc, xc = (H - 1) / 2.0, (W - 1) / 2.0

    p_u = sy * ((y_w - yc) * cos_t - (x_w - xc) * sin_t)
    p_v = (y_w - yc) * sin_t + (x_w - xc) * cos_t

    seeds_y = rng.uniform(0, H, size=n_seeds)
    seeds_x = rng.uniform(0, W, size=n_seeds)
    s_u = sy * ((seeds_y - yc) * cos_t - (seeds_x - xc) * sin_t)
    s_v = (seeds_y - yc) * sin_t + (seeds_x - xc) * cos_t

    # Radial weight (Laguerre/Power diagram) for heterogeneous sizes
    if size_spread > 0:
        w_rad = rng.uniform(0.0, float(size_spread), size=n_seeds)
    else:
        w_rad = np.zeros(n_seeds, dtype=np.float64)

    pu_flat, pv_flat = p_u.ravel(), p_v.ravel()
    power = (pu_flat[:, None] - s_u[None, :]) ** 2 + (pv_flat[:, None] - s_v[None, :]) ** 2 - (w_rad[None, :] ** 2)

    N = H * W
    row_idx = np.arange(N)
    cand = np.argpartition(power, kth=1, axis=1)[:, :2]
    p0 = power[row_idx, cand[:, 0]]
    p1 = power[row_idx, cand[:, 1]]
    swap = p1 < p0

    idx1 = np.where(swap, cand[:, 1], cand[:, 0])
    idx2 = np.where(swap, cand[:, 0], cand[:, 1])
    h = np.where(swap, p0 - p1, p1 - p0)

    dh_dpu = 2.0 * (s_u[idx1] - s_u[idx2])
    dh_dpv = 2.0 * (s_v[idx1] - s_v[idx2])
    dh_du = sy * dh_dpu
    dh_dv = dh_dpv

    dh_dyw = dh_du * cos_t + dh_dv * sin_t
    dh_dxw = -dh_du * sin_t + dh_dv * cos_t

    dh_dy = dh_dyw * (1.0 + dwy_dy.ravel()) + dh_dxw * dwx_dy.ravel()
    dh_dx = dh_dyw * dwy_dx.ravel() + dh_dxw * (1.0 + dwx_dx.ravel())
    grad_norm = np.sqrt(dh_dy**2 + dh_dx**2) + 1e-6

    d_edge = np.clip((h / grad_norm).reshape(H, W), 0.0, 1e6)
    return idx1.reshape(H, W).astype(np.int32), idx2.reshape(H, W).astype(np.int32), d_edge.astype(np.float32)


def add_elliptical_inclusions(
    layer_map, idx_A, idx_B, dist_mix, sigma_mix, inc_tpl_ids, rng, n_inc=2, inc_sigma=0.9
):
    """Insert elliptical inclusions with soft transitions at edges"""
    H, W = layer_map.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)

    for _ in range(n_inc):
        cy = rng.uniform(0.28 * H, 0.72 * H)
        cx = rng.uniform(0.18 * W, 0.82 * W)
        ry = rng.uniform(0.06 * H, 0.12 * H)
        rx = rng.uniform(0.07 * W, 0.15 * W)
        ang = rng.uniform(0, np.pi)
        cos_a, sin_a = np.cos(ang), np.sin(ang)

        u = (yy - cy) * cos_a + (xx - cx) * sin_a
        v = -(yy - cy) * sin_a + (xx - cx) * cos_a
        r_norm = np.sqrt((u / ry) ** 2 + (v / rx) ** 2)
        denom = np.maximum(r_norm, 1e-6)
        grad_mag = np.sqrt((u / (ry**2 * denom)) ** 2 + (v / (rx**2 * denom)) ** 2) + 1e-6
        d_ell = np.abs(r_norm - 1.0) / grad_mag

        idx_inc = int(rng.choice(inc_tpl_ids))
        prev_A = idx_A.copy()
        inside = r_norm <= 1.0

        idx_A[inside] = idx_inc
        idx_B[inside] = prev_A[inside]
        dist_mix[inside] = d_ell[inside]
        sigma_mix[inside] = inc_sigma
        layer_map[inside] = 4

        near_out = (~inside) & (d_ell < dist_mix)
        idx_B[near_out] = idx_inc
        dist_mix[near_out] = d_ell[near_out]
        sigma_mix[near_out] = inc_sigma

def build_microstructure(
    H, W, templates, valid_mask, preset="lamella_curved",
    allow_rotations=True, holdout_keys=None, seed=42, centre=(127.5, 127.5)
):
    rng = np.random.default_rng(seed)
    holdout_set = set(holdout_keys or [])

    col_keys = [k for k in templates if k.startswith("top_columnar") and k not in holdout_set]
    if_keys  = [k for k in templates if k.startswith("interface") and k not in holdout_set]
    lg_keys  = [k for k in templates if k.startswith("grain_") and k not in holdout_set]
    am_keys  = [k for k in templates if k.startswith("amorphous") and k not in holdout_set]

    bank, bank_meta = [], []
    def add_tpl(name, angle, role):
        idx = len(bank)
        bank.append(rotate_centered_dp(templates[name], angle, centre))
        bank_meta.append((name, float(angle), role))
        return idx

    # FIX (realism): real grain boundaries in 1a are ~1-2 px wide; keep a range that includes them
    boundary_sigma = float(rng.uniform(0.4, 1.5))
    interface_sigma = float(rng.uniform(0.4, 1.2))
    yy = np.arange(H, dtype=np.float32)[:, None]
    x = np.arange(W, dtype=np.float32)

    if preset == "polycrystalline_equiaxed":
        # All FOV is crystalline (no horizontal layes -> anti-bias on y)
        all_grain_keys = lg_keys + col_keys
        n_grains = int(rng.integers(7, 18))
        g_ids = np.array([
            add_tpl(str(rng.choice(all_grain_keys)),
                    float(rng.uniform(-90, 90)) if allow_rotations else 0.0, "equiaxed")
            for _ in range(n_grains)
        ], dtype=np.int32)

        warp_amp = float(rng.uniform(0.0, 4.5))
        size_spread = float(rng.uniform(0.0, 8.0))
        g1, g2, d_edge = generalized_voronoi(
            H, W, n_grains, y_scale=rng.uniform(0.7, 1.3),
            angle_deg=rng.uniform(-45, 45),
            warp_amp=warp_amp, warp_sigma=rng.uniform(8, 13),
            size_spread=size_spread, rng=rng,
        )
        layer_map = np.full((H, W), 2, dtype=np.int32)
        idx_A = g_ids[g1]
        idx_B = g_ids[g2]
        dist_mix = d_edge
        sigma_mix = np.full((H, W), boundary_sigma, dtype=np.float32)

        pocket_keys = if_keys + am_keys
        if pocket_keys and rng.random() < 0.65:
            inc_ids = [add_tpl(str(rng.choice(pocket_keys)), 0.0, "inclusion")]
            add_elliptical_inclusions(
                layer_map, idx_A, idx_B, dist_mix, sigma_mix, inc_ids, rng, n_inc=1, inc_sigma=interface_sigma
            )

    else:
        idx_am = add_tpl(am_keys[0], 0.0, "amorphous")
        has_interface = len(if_keys) > 0
        idx_if = add_tpl(if_keys[0], 0.0, "interface") if has_interface else None

        n_col = int(rng.integers(7, 16))
        n_lg = int(rng.integers(4, 10))
        col_ids = np.array([
            add_tpl(str(rng.choice(col_keys)),
                    float(rng.uniform(-25, 25)) if allow_rotations else 0.0, "columnar")
            for _ in range(n_col)
        ], dtype=np.int32)
        lg_ids = np.array([
            add_tpl(str(rng.choice(lg_keys)),
                    float(rng.uniform(-90, 90)) if allow_rotations else 0.0, "large_grain")
            for _ in range(n_lg)
        ], dtype=np.int32)

        if preset == "lamella_standard":
            col_cfg = dict(y_scale=0.25, angle_deg=0.0, warp_amp=0.0, size_spread=0.0)
            lg_cfg  = dict(y_scale=0.95, angle_deg=0.0, warp_amp=0.0, size_spread=0.0)
            slope = 0.0
        elif preset in ("lamella_curved", "lamella_rotated_map", "lamella_inclusions"):
            col_cfg = dict(y_scale=rng.uniform(0.20, 0.35), angle_deg=rng.uniform(-8, 8),
                           warp_amp=rng.uniform(2.0, 4.0), warp_sigma=rng.uniform(8, 12),
                           size_spread=rng.uniform(0.0, 5.0))
            lg_cfg  = dict(y_scale=rng.uniform(0.75, 1.25), angle_deg=rng.uniform(-30, 30),
                           warp_amp=rng.uniform(3.0, 5.5), warp_sigma=rng.uniform(8, 14),
                           size_spread=rng.uniform(2.0, 9.0))
            slope = float(rng.uniform(-0.04, 0.04))
        elif preset == "lamella_tilted":
            tilt = float(rng.choice([-1.0, 1.0]) * rng.uniform(15.0, 35.0))
            col_cfg = dict(y_scale=rng.uniform(0.22, 0.34), angle_deg=tilt,
                           warp_amp=rng.uniform(0.5, 2.0), warp_sigma=10.0, size_spread=2.0)
            lg_cfg  = dict(y_scale=rng.uniform(0.80, 1.20), angle_deg=-0.5 * tilt,
                           warp_amp=rng.uniform(1.0, 3.0), warp_sigma=11.0, size_spread=4.0)
            slope = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.11))
        else:
            raise ValueError(f"Preset unknown: {preset}")

        col_frac = float(rng.uniform(0.14, 0.24))
        am_frac  = float(rng.uniform(0.76, 0.88))
        x_norm = (x - W / 2.0) / W

        y_col_if = col_frac * H + slope * H * x_norm + rng.uniform(0.5, 1.8) * np.sin(
            2 * np.pi * x / (W * rng.uniform(0.6, 1.2)) + rng.uniform(0, 6.28)
        )
        y_if_lg = y_col_if + (rng.uniform(2.2, 4.5) if has_interface else 0.0)
        y_lg_am = am_frac * H + 0.5 * slope * H * x_norm + rng.uniform(0.03, 0.08) * H * np.sin(
            2 * np.pi * x / (W * rng.uniform(0.5, 1.2)) + rng.uniform(0, 6.28)
        )

        layer_map = np.zeros((H, W), dtype=np.int32)
        if has_interface:
            layer_map[yy >= y_col_if[None, :]] = 1
        layer_map[yy >= y_if_lg[None, :]] = 2
        layer_map[yy >= y_lg_am[None, :]] = 3

        col_g1, col_g2, col_d = generalized_voronoi(H, W, n_col, rng=rng, **col_cfg)
        lg_g1, lg_g2, lg_d    = generalized_voronoi(H, W, n_lg,  rng=rng, **lg_cfg)

        idx_A = np.zeros((H, W), dtype=np.int32)
        idx_B = np.zeros((H, W), dtype=np.int32)
        dist_mix = np.full((H, W), 1e6, dtype=np.float32)
        sigma_mix = np.full((H, W), boundary_sigma, dtype=np.float32)

        m0 = layer_map == 0
        idx_A[m0] = col_ids[col_g1[m0]]; idx_B[m0] = col_ids[col_g2[m0]]; dist_mix[m0] = col_d[m0]
        if has_interface:
            m1 = layer_map == 1
            idx_A[m1] = idx_if; idx_B[m1] = idx_if
        m2 = layer_map == 2
        idx_A[m2] = lg_ids[lg_g1[m2]]; idx_B[m2] = lg_ids[lg_g2[m2]]; dist_mix[m2] = lg_d[m2]
        m3 = layer_map == 3
        idx_A[m3] = idx_am; idx_B[m3] = idx_am

        interfaces = [(y_lg_am, 2, 3, lambda m: lg_ids[lg_g1[m]], lambda m: idx_am)]
        if has_interface:
            interfaces.extend([
                (y_col_if, 0, 1, lambda m: col_ids[col_g1[m]], lambda m: idx_if),
                (y_if_lg,  1, 2, lambda m: idx_if, lambda m: lg_ids[lg_g1[m]]),
            ])
        else:
            interfaces.append((y_col_if, 0, 2, lambda m: col_ids[col_g1[m]], lambda m: lg_ids[lg_g1[m]]))

        for y_bound, l_top, l_bot, get_top, get_bot in interfaces:
            d_if = np.abs(yy - y_bound[None, :])
            near_top = (layer_map == l_top) & (d_if < dist_mix)
            idx_B[near_top] = get_bot(near_top); dist_mix[near_top] = d_if[near_top]; sigma_mix[near_top] = interface_sigma
            near_bot = (layer_map == l_bot) & (d_if < dist_mix)
            idx_B[near_bot] = get_top(near_bot); dist_mix[near_bot] = d_if[near_bot]; sigma_mix[near_bot] = interface_sigma

        if preset == "lamella_inclusions":
            inc_pool = if_keys + col_keys
            inc_ids = [add_tpl(str(rng.choice(inc_pool)), float(rng.uniform(-45, 45)), "inclusion")
                       for _ in range(2)]
            add_elliptical_inclusions(
                layer_map, idx_A, idx_B, dist_mix, sigma_mix,
                inc_ids, rng, n_inc=int(rng.integers(1, 4)), inc_sigma=interface_sigma
            )

    template_bank = np.stack(bank, axis=0)
    weight_A = (0.5 + 0.5 * erf(dist_mix / (np.sqrt(2.0) * sigma_mix))).astype(np.float32)
    weight_A[idx_A == idx_B] = 1.0

    w_clip = np.clip(weight_A, 1e-7, 1.0 - 1e-7)
    mix_entropy = (-(w_clip * np.log2(w_clip) + (1.0 - w_clip) * np.log2(1.0 - w_clip))).astype(np.float32)
    rot_lookup = np.array([m[1] for m in bank_meta], dtype=np.float32)

    maps = {
        "idx_A": idx_A,
        "idx_B": idx_B,
        "weight_A": weight_A,
        "mix_entropy": mix_entropy,
        "layer_map": layer_map,
        "rotation_deg": rot_lookup[idx_A],
    }

    if preset == "lamella_rotated_map":
        k_rot = int(rng.choice([1, 2, 3]))  # 90°, 180° o 270°
        maps = {k: np.ascontiguousarray(np.rot90(v, k=k_rot)) for k, v in maps.items()}

    return template_bank, bank_meta, maps

def _generate_single_row(
    idx_A_row, idx_B_row, w_row, art_row,
    template_bank, valid_mask, detector_gain, readout_sigma, intensity_jitter, row_seed,
    snr_factor=1.0,
):
    rng = np.random.default_rng(row_seed)
    W = len(w_row)
    row = np.empty((W, 256, 256), dtype=np.float32)
    eff_gain = detector_gain / float(snr_factor)

    for x in range(W):
        w = w_row[x]
        dp = w * template_bank[idx_A_row[x]] + (1.0 - w) * template_bank[idx_B_row[x]]
        dp = dp * float(1.0 + rng.normal(0.0, intensity_jitter))

        art = art_row[x]
        if art == 1:
            sy = rng.choice([-1, 1]) * rng.uniform(1.5, 4.0)
            sx = rng.choice([-1, 1]) * rng.uniform(1.5, 4.0)
            dp = ndi_shift(dp, shift=(sy, sx), order=1, mode="nearest")
        elif art == 3:
            dp = dp * rng.uniform(0.05, 0.15)

        lam = np.clip(dp / eff_gain, 0.0, None)
        if lam.max() > 1e7:
            counts = np.clip(lam + np.sqrt(lam) * rng.normal(size=lam.shape), 0.0, None).astype(np.float32)
        else:
            counts = rng.poisson(lam).astype(np.float32)

        dp_noisy = counts * eff_gain
        if readout_sigma > 0:
            dp_noisy += rng.normal(0.0, readout_sigma / np.sqrt(snr_factor), size=(256, 256)).astype(np.float32)

        if art == 2:
            for _ in range(int(rng.integers(3, 9))):
                ky, kx = int(rng.integers(25, 230)), int(rng.integers(25, 230))
                dp_noisy[ky, kx] += float(rng.uniform(3.0, 8.0) * max(dp.max(), 1e-6))

        # FIX: detector effects come LAST and are the same for every pattern:
        # 12-bit saturation, then the fixed dead square / edges of the real detector
        dp_noisy = np.clip(dp_noisy, 0.0, SATURATION)
        dp_noisy[~valid_mask] = 0.0
        row[x] = dp_noisy
    return row


def save_cube_hspy(
    output_path, template_bank, maps, valid_mask, axes_info=None,
    detector_gain=1.0, readout_sigma=0.0, snr_factor=1.0,
    intensity_jitter=0.025, inject_artefacts=False, seed=42, preset_name="",
):
    rng = np.random.default_rng(seed)
    idx_A, idx_B, weight_A = maps["idx_A"], maps["idx_B"], maps["weight_A"]
    H, W = idx_A.shape

    artefact_map = np.zeros((H, W), dtype=np.int32)
    if inject_artefacts:
        coords = np.argwhere(np.ones((H, W), dtype=bool))
        rng.shuffle(coords)
        n1 = max(8, int(0.015 * H * W))
        n2 = max(8, int(0.015 * H * W))
        n3 = max(6, int(0.010 * H * W))
        for y, x in coords[:n1]:                    artefact_map[y, x] = 1
        for y, x in coords[n1 : n1 + n2]:           artefact_map[y, x] = 2
        for y, x in coords[n1 + n2 : n1 + n2 + n3]: artefact_map[y, x] = 3

    row_seeds = rng.integers(0, 2**31 - 1, size=H)
    lazy_rows = [
        da.from_delayed(
            dask.delayed(_generate_single_row)(
                idx_A[y], idx_B[y], weight_A[y], artefact_map[y],
                template_bank, valid_mask, detector_gain, readout_sigma,
                intensity_jitter, int(row_seeds[y]), snr_factor,
            ),
            shape=(W, 256, 256),
            dtype=np.float32,
        )
        for y in range(H)
    ]
    dask_cube = da.stack(lazy_rows, axis=0)
    sig = hs.signals.LazySignal2D(dask_cube) if hasattr(hs.signals, "LazySignal2D") else hs.signals.Signal2D(dask_cube.compute())

    if axes_info is not None and len(axes_info) == 4:
        for info, ax_dst in zip(axes_info, sig.axes_manager._axes):
            ax_dst.name = info["name"]
            ax_dst.scale = info["scale"]
            ax_dst.offset = info["offset"]
            ax_dst.units = info["units"]

    gt_dict = {k: v for k, v in maps.items()}
    gt_dict["artefact_map"] = artefact_map
    gt_dict["grain_id"] = maps["idx_A"].astype(np.int32)                  # one id per grain instance
    gt_dict["boundary_map"] = (maps["weight_A"] < 0.95).astype(np.int32)   # mixed pixels
    sig.original_metadata.add_dictionary({
        "preset": preset_name,
        "seed": int(seed),
        "ground_truth": gt_dict,
        "valid_detector_mask": valid_mask,
    })

    sig.save(output_path, overwrite=True)


def generate_dataset_suite(
    hspy_path,
    output_dir="semisynth_suite",
    presets=(
        "lamella_standard",
        "lamella_curved",
        "lamella_tilted",
        "lamella_inclusions",
        "polycrystalline_equiaxed",
        "lamella_rotated_map",
    ),
    H=64, W=64,
    snr_factor=1.0,
    inject_artefacts=False,
    holdout_keys=None,
    base_seed=100,
    cache_path="sb2se3_templates_cache.npz",
):
    os.makedirs(output_dir, exist_ok=True)
    templates, valid_mask, gain, r_sigma, axes_info, centre = get_or_build_template_cache(
        hspy_path, cache_path=cache_path
    )

    n = len(presets)
    fig, axes = plt.subplots(n, 3, figsize=(10.5, 3.1 * n))
    if n == 1:
        axes = axes[None, :]

    for i, preset in enumerate(presets):
        seed = base_seed + i * 17
        bank, meta, maps = build_microstructure(
            H=H, W=W, templates=templates, valid_mask=valid_mask,
            preset=preset, allow_rotations=True, holdout_keys=holdout_keys, seed=seed, centre=centre,
        )
        out_file = os.path.join(output_dir, f"sb2se3_{i:02d}_{preset}.hspy")
        save_cube_hspy(
            out_file, bank, maps, valid_mask, axes_info=axes_info,
            detector_gain=gain, readout_sigma=r_sigma, snr_factor=snr_factor,
            inject_artefacts=inject_artefacts, seed=seed, preset_name=preset,
        )
        print(f"[{i+1}/{n}] Saved: {out_file}")

        axes[i, 0].imshow(maps["layer_map"], cmap="tab10", vmin=0, vmax=4)
        axes[i, 0].set_title(f"{i:02d} {preset}\n(0=Col 1=Int 2=Gr 3=Am 4=Inc)", fontsize=8.5)
        axes[i, 1].imshow(maps["idx_A"], cmap="nipy_spectral")
        axes[i, 1].set_title("ID grains / orientations", fontsize=8.5)
        axes[i, 2].imshow(maps["mix_entropy"], cmap="magma", vmin=0, vmax=1)
        axes[i, 2].set_title("Mixing entropy (1 = 50/50)", fontsize=8.5)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    preview_path = os.path.join(output_dir, "suite_preview.png")
    plt.savefig(preview_path, dpi=140)
    plt.close(fig)
    print(f"Done: {preview_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: python Generation_fixed.py <real dataset .hspy> [output folder]")
    HSPY_FILE = sys.argv[1]   # templates are cached after the first run (sb2se3_templates_cache.npz)

    generate_dataset_suite(
        hspy_path=HSPY_FILE,
        output_dir=sys.argv[2] if len(sys.argv) > 2 else "semisynth_suite",
        H=64, W=64,
        snr_factor=1.0,          # Up to 2.0 or 3.0 for clearer pattern
        inject_artefacts=False,  # Use True on dataset for test/validation for outliers
        holdout_keys=None,       # E.g. ["grain_left"] on training dataset to leave our one class
        base_seed=100,
    )