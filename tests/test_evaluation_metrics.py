"""Parity of evaluation.metrics with scikit-image reference implementations."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from evaluation.metrics import full_reference_metrics, psnr, quantize_8bit, rgb_to_y, ssim

skimage_metrics = pytest.importorskip("skimage.metrics")


def _pair(seed: int, height: int = 40, width: int = 52, noise: float = 0.08):
    gen = torch.Generator().manual_seed(seed)
    target = torch.rand((3, height, width), generator=gen)
    target = torch.nn.functional.avg_pool2d(target.unsqueeze(0), 3, 1, 1).squeeze(0)
    prediction = (target + noise * torch.randn(target.shape, generator=gen)).clamp(0, 1)
    return quantize_8bit(prediction), quantize_8bit(target)


def _hwc(image: torch.Tensor) -> np.ndarray:
    return image.permute(1, 2, 0).double().numpy()


def _skimage_ssim(a: np.ndarray, b: np.ndarray, multichannel: bool) -> float:
    kwargs = dict(data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    if multichannel:
        try:
            return skimage_metrics.structural_similarity(a, b, channel_axis=-1, **kwargs)
        except TypeError:  # scikit-image < 0.19
            return skimage_metrics.structural_similarity(a, b, multichannel=True, **kwargs)
    return skimage_metrics.structural_similarity(a, b, **kwargs)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rgb_ssim_matches_skimage(seed: int) -> None:
    prediction, target = _pair(seed)
    expected = _skimage_ssim(_hwc(prediction), _hwc(target), multichannel=True)
    assert ssim(prediction, target) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("seed", [3, 4])
def test_y_channel_ssim_matches_skimage(seed: int) -> None:
    prediction, target = _pair(seed)
    y_pred = rgb_to_y(prediction)[0, 0].numpy()
    y_target = rgb_to_y(target)[0, 0].numpy()
    expected = _skimage_ssim(y_pred, y_target, multichannel=False)
    assert ssim(prediction, target, y_channel=True) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("seed", [5, 6])
def test_psnr_matches_skimage(seed: int) -> None:
    prediction, target = _pair(seed)
    expected = skimage_metrics.peak_signal_noise_ratio(_hwc(target), _hwc(prediction), data_range=1.0)
    # Reference images are float32 k/255 values; we re-quantize in float64.
    assert psnr(prediction, target) == pytest.approx(expected, abs=1e-6)


def test_shave_crops_borders_before_measuring() -> None:
    prediction, target = _pair(7)
    corrupted = prediction.clone()
    corrupted[:, :2, :] = 1 - corrupted[:, :2, :]  # damage only the top 2 rows
    assert psnr(corrupted, target, shave=2) == pytest.approx(psnr(prediction, target, shave=2))
    assert psnr(corrupted, target) < psnr(prediction, target)


def test_identical_images_score_perfectly() -> None:
    _, target = _pair(8)
    assert math.isinf(psnr(target, target))
    assert ssim(target, target) == pytest.approx(1.0)


def test_y_channel_matches_matlab_rgb2ycbcr_range() -> None:
    black, white = torch.zeros(3, 1, 1), torch.ones(3, 1, 1)
    assert float(rgb_to_y(black)) == pytest.approx(16 / 255)
    assert float(rgb_to_y(white)) == pytest.approx(235 / 255)


def test_ssim_tracks_degradation_strength() -> None:
    clean = _pair(9, noise=0.0)[1]
    light = _pair(9, noise=0.02)[0]
    heavy = _pair(9, noise=0.2)[0]
    assert ssim(light, clean) > ssim(heavy, clean)
    # The old 3x3 box / channel-mean metric saturated near 0.99; the
    # standard metric must separate a heavy corruption clearly.
    assert ssim(heavy, clean) < 0.8


def test_full_reference_metrics_reports_all_keys_and_rejects_mismatch() -> None:
    prediction, target = _pair(10)
    report = full_reference_metrics(prediction, target, shave=2)
    assert set(report) == {"psnr", "psnr_y", "ssim", "ssim_rgb"}
    with pytest.raises(ValueError):
        psnr(prediction, target[:, :-1])
