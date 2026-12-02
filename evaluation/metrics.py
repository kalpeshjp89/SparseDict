"""Standard full-reference image-quality metrics for low-level vision.

Conventions follow common restoration practice (e.g. BasicSR / MATLAB):

- Images are float tensors in [0, 1], shape (3, H, W) or (N, 3, H, W).
- ``quantize=True`` rounds both images to 8-bit levels first, as when
  metrics are computed on saved PNG outputs.
- ``y_channel=True`` evaluates the BT.601 luma channel of MATLAB
  ``rgb2ycbcr`` (Y in [16, 235] / 255); SR papers report this.
- ``shave`` removes that many border pixels on every side (SR papers shave
  ``scale`` pixels).
- SSIM matches ``skimage.metrics.structural_similarity(..., data_range=1,
  gaussian_weights=True, sigma=1.5, use_sample_covariance=False)``: an
  11x11 Gaussian window, constants K1=0.01, K2=0.03, averaged over the
  'valid' region (skimage crops the 5-pixel border before averaging). For
  RGB the per-channel SSIM values are averaged, as skimage does with
  ``channel_axis``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_GAUSSIAN_SIGMA = 1.5
_GAUSSIAN_RADIUS = 5  # skimage: int(truncate * sigma + 0.5) with truncate=3.5
_K1, _K2 = 0.01, 0.03


def _as_batch(image: torch.Tensor) -> torch.Tensor:
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.dim() != 4:
        raise ValueError(f"expected (C, H, W) or (N, C, H, W); got {tuple(image.shape)}")
    return image.to(torch.float64)


def quantize_8bit(image: torch.Tensor) -> torch.Tensor:
    return image.clamp(0, 1).mul(255.0).round().div(255.0)


def rgb_to_y(image: torch.Tensor) -> torch.Tensor:
    """BT.601 luma as MATLAB rgb2ycbcr, returned in [16/255, 235/255]."""
    image = _as_batch(image)
    if image.size(1) != 3:
        raise ValueError("rgb_to_y expects 3 channels")
    weights = image.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return (image.mul(weights).sum(dim=1, keepdim=True) + 16.0) / 255.0


def _prepare(
    prediction: torch.Tensor,
    target: torch.Tensor,
    shave: int,
    y_channel: bool,
    quantize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    prediction, target = _as_batch(prediction), _as_batch(target)
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {tuple(prediction.shape)} and target {tuple(target.shape)} differ"
        )
    if quantize:
        prediction, target = quantize_8bit(prediction), quantize_8bit(target)
    else:
        prediction, target = prediction.clamp(0, 1), target.clamp(0, 1)
    if y_channel:
        prediction, target = rgb_to_y(prediction), rgb_to_y(target)
    if shave > 0:
        if prediction.size(-2) <= 2 * shave or prediction.size(-1) <= 2 * shave:
            raise ValueError(f"image too small to shave {shave} pixels")
        prediction = prediction[..., shave:-shave, shave:-shave]
        target = target[..., shave:-shave, shave:-shave]
    return prediction, target


def psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    shave: int = 0,
    y_channel: bool = False,
    quantize: bool = True,
) -> float:
    """PSNR in dB with data range 1. Returns ``inf`` for identical images."""
    prediction, target = _prepare(prediction, target, shave, y_channel, quantize)
    mse = float(torch.mean((prediction - target) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    coordinates = torch.arange(
        -_GAUSSIAN_RADIUS, _GAUSSIAN_RADIUS + 1, dtype=dtype, device=device
    )
    kernel_1d = torch.exp(-(coordinates**2) / (2 * _GAUSSIAN_SIGMA**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    return torch.outer(kernel_1d, kernel_1d)


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    shave: int = 0,
    y_channel: bool = False,
    quantize: bool = True,
) -> float:
    """Mean SSIM (Wang et al. 2004) with an 11x11 Gaussian window, sigma 1.5."""
    prediction, target = _prepare(prediction, target, shave, y_channel, quantize)
    window_size = 2 * _GAUSSIAN_RADIUS + 1
    if prediction.size(-2) < window_size or prediction.size(-1) < window_size:
        raise ValueError(f"SSIM needs at least {window_size}x{window_size} pixels")
    channels = prediction.size(1)
    window = _gaussian_window(prediction.dtype, prediction.device)
    window = window.expand(channels, 1, window_size, window_size).contiguous()

    def filt(value: torch.Tensor) -> torch.Tensor:
        return F.conv2d(value, window, groups=channels)  # 'valid' region only

    mu_x, mu_y = filt(prediction), filt(target)
    sigma_xx = filt(prediction * prediction) - mu_x**2
    sigma_yy = filt(target * target) - mu_y**2
    sigma_xy = filt(prediction * target) - mu_x * mu_y
    c1, c2 = _K1**2, _K2**2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sigma_xx + sigma_yy + c2)
    )
    # Mean per image and channel, then over channels and batch (skimage order).
    return float(ssim_map.mean(dim=(-2, -1)).mean())


def full_reference_metrics(
    prediction: torch.Tensor, target: torch.Tensor, shave: int = 0
) -> dict[str, float]:
    """All metrics the benchmark reports for one image pair."""
    return {
        "psnr": psnr(prediction, target, shave=shave),
        "psnr_y": psnr(prediction, target, shave=shave, y_channel=True),
        "ssim": ssim(prediction, target, shave=shave, y_channel=True),
        "ssim_rgb": ssim(prediction, target, shave=shave),
    }
