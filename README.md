# ARM_hackathon — 4D-STEM segmentation with validated uncertainty

Repository of the ARM_hackathon group, participating in the ML for Electron Microscopy Hackathon, 3rd edition.

Authors: Cicconardi Andrea, Lizzano Mattia, Ansari Reza

Data: scanning precession electron diffraction (4D-STEM / SPED) of an Sb₂Se₃ lamella, three areas (1a, 1b, 1c).

The project makes segmentation maps that come with per-pixel uncertainty. It splits "how sure are we?" into three separate questions, gives each one its own tool, and **tests each tool against ground truth** on simulated data:

| Question about a pixel | Tool | Validation (simulated data with known truth) |
|---|---|---|
| **Is it a mixture of crystals?** (e.g. a grain boundary) | NMF unmixing with estimated pure patterns ("endmembers"); NMF-VAE for a standard deviation on every fraction | finds mixed pixels with AUROC 0.93 (GMM entropy: 0.55); fraction error 0.03–0.09 instead of 0.16–0.24 for plain NMF; declared std / actual std = 1.09 |
| **Is its pattern unusual?** (noise, artefact, unmodelled structure) | VAE encoder sigma, reconstruction error, misfit of the linear mixture | visual on real data (unmodelled polycrystalline top layer) |
| **Is its cluster label right?** | VAE + Gaussian mixture; label confidence calibrated on simulated data | expected calibration error 0.15 → 0.07 |

One result about generalisation: an encoder trained on some samples segments a **sample it has never seen** almost as well as one trained on that sample, **if the clustering step is redone on the new sample**. Mean ARI against true grains on 12 unseen simulated samples: 0.79 (encoder that saw the source data: 0.80). With the clusters fixed at training time it was only 0.28–0.40.

---

## Repository layout

```
scripts/                   the pipeline (every script: python <script> --help)
  preprocess.py            raw 4D-STEM (.hspy, .app5, .mib, ...) -> compact, comparable patterns
  vae.py                   VAE + GMM: clusters, uncertainty maps; NMF decoder; apply a trained model
  eval.py                  segmentation / boundary / uncertainty metrics against a reference
  calibrate.py             signals -> calibrated P(label correct), reliability diagram, ECE
  compare_runs.py          leave-one-area-out comparison of vae.py models
  generalisation.py        segmentation of unseen simulated samples, several methods, ARI vs truth
  nmf_mixing.py            are NMF fractions right? (synthetic data with known fractions)
  nmf_real.py              mixing fractions + their uncertainty on real data
  bg_subtract.py           optional: radial background subtraction (spots only)
  export_ground_truth.py   simulated .hspy -> ground_truth.npz next to the preprocessed data
simulation/
  Generation_fixed.py      semi-synthetic generator from real templates (team member's code, with fixes)
reproduce/run_all.sh       every command behind the numbers above, in order
figures/                   the key figures (described below)
```

The data are **not** in the repository (several GB). Outputs are not tracked either (see `.gitignore`).

## Installation

Python ≥ 3.10 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

PyTorch is needed only by `vae.py` and `nmf_real.py --nmfvae`. HyperSpy is optional: `preprocess.py` falls back to `h5py` for `.hspy` files.
Everything runs on CPU. The longest step, the VAE on the three real areas (~41 000 patterns), takes about 20 minutes on 2 cores.

## Quick start

```bash
# 1. preprocess (log intensities, for clustering); check quicklook.png in the output folder
python scripts/preprocess.py 1b_com_aligned.hspy --out "Data 1b" --center-to 128,128

# 2. train VAE + GMM on one or more areas
python scripts/vae.py --data "Data 1a" "Data 1b" "Data 1c" --out vae_abc --k 12 --epochs 12 --warmup 4

# 3. a NEW sample: reuse the trained encoder, fit the clustering on the new sample only
python scripts/vae.py --data "Data new" --model vae_abc/model.pt --gmm per-area --k 8 --out vae_new

# 4. mixing fractions (linear intensities: a mixture of two crystals is a SUM of intensities)
python scripts/preprocess.py 1a_aligned.hspy --out "Data 1a lin" --transform none --center-to 128,128
python scripts/nmf_real.py --data "Data 1a lin" --k 6 --out nmf_real_1a
```

## The pipeline, step by step

**1. Preprocessing (`preprocess.py`).** Each step is detected from the data and written to `meta.json`:
- drop the unstable scan rows at the start of the scan;
- mask dead and hot pixels, the direct beam and the detector edge;
- optionally shift every pattern so the beam sits on the same pixel in all datasets;
- 4×4 binning (256² → 64² pixels);
- log transform (or none, for unmixing);
- normalise every pattern to mean 1, which removes the effect of thickness and dose.

`quicklook.png` is the visual check: mean pattern with the valid area, virtual bright and dark field, centre-of-mass deviation (alignment), and one preprocessed pattern. Long jobs can be split with `--max-seconds` and resumed.

**2. VAE + Gaussian mixture (`vae.py`).**
- **Encoder:** each pattern becomes a point μ in an 8-dimensional latent space, with an uncertainty σ.
- **Clustering:** a Gaussian mixture on μ gives the clusters and the entropy of each pixel's assignment.
- **Outputs:** maps of labels, entropy, σ and reconstruction error on the scan grid.
- **`--decoder nmf`:** every pattern is modelled as a non-negative sum of K basis patterns. This gives fractions, and drawing several latent samples gives their standard deviation.
- **Several datasets:** pass more than one folder to `--data`. `--train-on` makes leave-one-area-out runs, `--model` applies a trained model to new data, and `--gmm per-area` refits the clustering on each sample.

**3. Mixing fractions (`nmf_mixing.py`, `nmf_real.py`).**
- **The problem:** plain NMF fractions are compressed towards the middle, because NMF basis patterns are not the pure patterns.
- **The fix:**
  1. take the 2% of pixels where each component is strongest as estimates of the pure patterns;
  2. express every pattern, or every NMF-VAE basis for each latent draw, in terms of them.
- **Real data:** endmembers without Bragg spots (amorphous material, vacuum, a thick edge) are detected automatically as "background". Crystal impurity is computed over the crystalline endmembers only.

**4. Evaluation (`eval.py`, `calibrate.py`, `compare_runs.py`, `generalisation.py`).**
- **Labels:** ARI, NMI, accuracy, boundary F1.
- **Uncertainty maps:** AUROC for finding mixed or wrong pixels, risk–coverage.
- **Calibration:** reliability diagrams and expected calibration error.

## Data used

| Data | What | Used for |
|---|---|---|
| `1a_aligned.hspy`, `1b_com_aligned.hspy`, `1c_full_FOV.hspy` | real SPED, 300 kV, precession 0.5°, Merlin detector; scans 133×127 (24 nm step), 97×180 and 97×77 (36 nm step) | everything on real data |
| `sb2se3_0x_*.hspy` (from 1a; sets 00, 01, 03) and `1b/`, `1c/` (00–05) | semi-synthetic 64×64 scans built from real templates (`simulation/Generation_fixed.py`), with grain, layer and mixing ground truth | calibration; generalisation to unseen samples |
| `synth/seed_1xx_*.hspy` | benchmark from a second generator (02_v4): 3 pattern classes, true fraction per pixel, controlled A–B mixing curve (`pair_dense`) | validation of the mixing fractions |

Simulated data must be preprocessed with `--drop-rows none`, so they stay aligned with the truth, and then `export_ground_truth.py`.

## Figures (`figures/`)

| File | Shows |
|---|---|
| `01_preprocessing_quicklook_1b.png` | what preprocessing produces and how to check it |
| `02_vae_joint_maps_1b.png` | clusters, GMM entropy, encoder σ, reconstruction error (joint model) |
| `03_leave_one_area_out_global_gmm.png` | an area never seen, with the training-time clusters: it fails |
| `04_generalisation_simulated_1b/1c.png` | same test on 12 simulated samples, per-sample clustering: ARI 0.79 |
| `05_unseen_real_1c_per_area_gmm.png` | real area 1c segmented by a model that never saw it |
| `06_calibration_reliability.png` | raw GMM confidence (≈1 everywhere, ~85% right) vs calibrated |
| `07_nmf_fractions_pair_dense.png` | NMF fractions compressed (slope 0.59) and fixed (0.93–0.97); declared vs actual std |
| `08_mixed_pixel_auroc.png` | which signal finds the truly mixed pixels |
| `09_mixing_maps_synthetic.png` | true vs estimated impurity, std, GMM entropy |
| `10_*_real_1a.png`, `11_nmf_real_1c.png` | fractions, crystal impurity, std and misfit on real data; estimated pure patterns |

## Reproducing the results

`reproduce/run_all.sh` lists every command in order, with the settings used. Edit the three paths at the top first.
The steps are:
1. preprocess the real data;
2. joint VAE training and leave-one-area-out folds;
3. preprocess the simulated data;
4. generalisation test;
5. calibration;
6. validation of the mixing fractions;
7. mixing fractions on the real data.

## Limitations

- **No ground truth on real data.** The checks there are physical consistency: grains pure inside, smooth changes across boundaries.
- **Simplified simulations.** The `synth` benchmark has 3 pattern types and about 100× lower dose than the real data.
- **Gradients inside a grain look like mixtures.** Continuous changes such as bending or thickness are read as mixing by linear unmixing.
- **Missing comparison with ASTAR.** The standard orientation mapping (template matching with its reliability index) has not been compared yet.

## Related work

- A. Bridger et al., *npj Comput. Mater.* 9 (2023): VAE + latent-space clustering for domain mapping in scanning electron nanobeam diffraction.
- Oxley, M.P., Ziatdinov, M., Dyck, O. et al. Probing atomic-scale symmetry breaking by rotationally invariant machine learning of multidimensional electron scattering. npj Comput Mater 7, 65 (2021). https://doi.org/10.1038/s41524-021-00527-3
- BERGH, T., JOHNSTONE, D.N., CROUT, P., HØGÅS, S., MIDGLEY, P.A., HOLMESTAD, R., VULLUM, P.E. and HELVOORT, A.T.J.V. (2020), Nanocrystal segmentation in scanning precession electron diffraction data. Journal of Microscopy, 279: 158-167. https://doi.org/10.1111/jmi.12850.
- Martineau, B.H., Johnstone, D.N., van Helvoort, A.T.J. et al. Unsupervised machine learning applied to scanning precession electron diffraction data. Adv Struct Chem Imag 5, 3 (2019). https://doi.org/10.1186/s40679-019-0063-3
