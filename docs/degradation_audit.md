# Degradation & Metric Audit (roadmap TODO 1.2)

Date: 2026-12-02. Scope: `data/universal_loader.py` (training),
`experiments/eval_benchmarks.py` (benchmark), `experiments/train_universal.py`
(validation metrics).

## Synthetic degradations: training vs benchmark

| Task | Training (`universal_loader`) | Benchmark **before** (≤ ccee569) | Benchmark **now** |
|---|---|---|---|
| SR x2/x3/x4 | bicubic, **antialias=True**, patch size multiple of s | bicubic, **no antialias**, no mod-crop, no border shave | shared `synthesize` (antialias); GT mod-cropped to s; shave s px |
| Denoise σ=15/25/50 | AWGN σ/255, clip | AWGN σ/255, clip (separate RNG) | shared `synthesize`, seed 2027+index |
| Derain | clean + 0.3·`_make_rain_layer` | same formula, but silent fallback to σ=25 noise on any exception | shared `synthesize` (no fallback) |
| Dehaze | I = J·t + A(1−t), **t~U[0.65,0.90], A~U[0.8,1.0] per channel** | **t~U[0.6,0.8], A=1** (white veil) | shared `synthesize` |
| Low-light | gamma~U[1.8,2.6] + N(0,0.01²) | **×0.3 linear scaling** | shared `synthesize` |
| JPEG | 8-bit round, PIL **quality 30** | PIL **quality 10** | shared `synthesize` (q30) |
| Desnow | flakes>0.995, 3×3 dilate, 0.75 blend | not evaluated | not evaluated by default (in `TASK_SCALES`) |

All synthetic degradations now come from one function,
`data/degradations.py::synthesize`, used by both training and the benchmark.
`tests/test_degradations.py` proves it is **bit-identical** to the
pre-refactor training code for every task (11 tasks x 3 seeds), so training
inputs did not change.

## Benchmark ground truth

| Set | Before | Now |
|---|---|---|
| CBSD68 | 544 images = 68 clean x 8 folders (`original`, `original_png`, `noisy5..50`) — noisy copies scored as clean targets | 68 (`original_png`, one copy) |
| SOTS | 1,542 = clear **and hazy** images as targets | synthetic: clear only (50 indoor + 492 outdoor); real pairs: `sots_indoor` / `sots_outdoor` hazy→clear |
| Urban100 | all images under the folder | HR only (LR copies dropped) |
| Rain100L/H | not used | real rainy→clean pairs (`rain100l`, `rain100h`) |

Each set's file list is fingerprinted (SHA-256 of sorted relative paths) in
the summary JSON, so two runs are comparable only if fingerprints match.

## Metrics

| | Before | Now (`evaluation/metrics.py`) |
|---|---|---|
| SSIM | 3x3 **box** window on the **RGB channel mean** (saturates ≈0.99) | 11x11 Gaussian σ=1.5, K1=0.01, K2=0.03, valid region — matches `skimage.metrics.structural_similarity(gaussian_weights=True, use_sample_covariance=False, data_range=1)` to 1e-6 |
| Reported SSIM | channel-mean | `ssim` = BT.601 **Y** channel (papers' convention); `ssim_rgb` = per-channel mean |
| PSNR | RGB, float | `psnr` RGB and `psnr_y` Y channel, on 8-bit-quantized images |
| SR border | none | shave `scale` pixels |
| Resize (`--max-side`) | bilinear, default 256 | bicubic, default 256; `--max-side 0` = full resolution (standard protocol) |

Training-time validation (`train_universal._metrics`) still uses an RGB
Gaussian SSIM with zero padding; it is only used for model selection, not for
reported numbers.

## Other harness fixes

- Model settings come from the checkpoint's `model_config` (Phase 3 ablations
  change `atoms_per_expert`); missing/mismatched weights now **fail** instead of
  being silently random (`strict=False` previously). Verified: run-4 `best.pt`
  loads with zero missing/unexpected keys.
- CPU latency ran the model twice per iteration; fixed.

## Open issue: test-set leakage

The training manifests include **CBSD68 (68) and SOTS clear (542)** — the same
images used as benchmark test sets. Numbers on these sets are not publishable
as-is. `scripts/make_universal_manifest.py --exclude-dir <test set>` removes
them by file content; standard practice is to train denoising on
BSD400/WED/DIV2K and dehazing on RESIDE ITS/OTS, keeping CBSD68 and SOTS for
testing only. This changes the training data, so it belongs to the next run
(Phase 3/4), not to a resume of run 4.
