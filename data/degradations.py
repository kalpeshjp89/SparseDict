"""Synthetic degradation operators shared by training and evaluation.

Every task's low-quality input is produced by :func:`synthesize`, so the
training loader (`data/universal_loader.py`) and the benchmark harness
(`experiments/eval_benchmarks.py`) apply byte-identical degradations. The
random draws are taken from the caller's ``generator`` in a fixed order, so a
given seed always yields the same corruption.

Protocol (all images are float RGB in [0, 1]):

- ``sr2/sr3/sr4``: bicubic downscale with anti-aliasing (MATLAB-``imresize``
  style) to ``(H // s, W // s)``; callers should mod-crop ``H, W`` to ``s``.
- ``denoise15/25/50``: additive white Gaussian noise, sigma/255, clipped.
- ``derain``: clean + 0.3 * procedural rain streak layer, clipped.
- ``desnow``: sparse flakes (rand > 0.995) dilated 3x3, blended at 0.75.
- ``dehaze``: atmospheric scattering ``I = J t + A (1 - t)`` with a global
  transmission ``t ~ U[0.65, 0.90]`` and per-channel airlight
  ``A ~ U[0.8, 1.0]`` (homogeneous haze, no depth map). This is the default
  (``haze_model="uniform"``) and the fixed evaluation protocol.
  ``haze_model="depth"`` instead uses a synthetic depth map ``d(x)`` in
  [0.1, 1] (far at the top, plus low-frequency variation) and
  ``t(x) = exp(-beta d(x))`` with ``beta ~ U[0.6, 2.0]``, giving
  spatially varying, heavier haze closer to SOTS (mean dark-channel
  transmission 0.47 on SOTS outdoor, obs #60). ``"mixed"`` picks one of the
  two per sample with probability 1/2. Training-only option (roadmap 3.2).
- ``lowlight``: gamma ``~ U[1.8, 2.6]`` darkening plus N(0, 0.01^2) noise.
- ``jpeg``: 8-bit quantization then PIL JPEG at quality 30.
"""

from __future__ import annotations

import io

import torch
import torch.nn.functional as F
from PIL import Image

from data.micro_loader import _make_rain_layer

TASK_SCALES = {
    "sr2": 2,
    "sr3": 3,
    "sr4": 4,
    "denoise15": 1,
    "denoise25": 1,
    "denoise50": 1,
    "derain": 1,
    "desnow": 1,
    "dehaze": 1,
    "lowlight": 1,
    "jpeg": 1,
}

# Parameters documented in one place so the audit table can be generated
# from code rather than copied by hand.
DEGRADATION_PARAMETERS = {
    "sr": {"kernel": "bicubic", "antialias": True, "scales": [2, 3, 4]},
    "denoise": {"distribution": "gaussian", "sigmas_255": [15, 25, 50]},
    "derain": {"rain_layer": "data.micro_loader._make_rain_layer", "blend": 0.3},
    "desnow": {"flake_threshold": 0.995, "dilation_kernel": 3, "blend": 0.75},
    "dehaze": {
        "model": "I = J*t + A*(1-t)",
        "transmission_range": [0.65, 0.90],
        "airlight_range_per_channel": [0.8, 1.0],
        # Training-only alternative (haze_model="depth"/"mixed"); evaluation
        # always uses the homogeneous model above.
        "training_option_depth": {
            "model": "I = J*t(x) + A*(1-t(x)), t(x) = exp(-beta*d(x))",
            "beta_range": [0.6, 2.0],
            "depth_range": [0.1, 1.0],
            "depth_map": "vertical ramp (far at top) + 4x4 bicubic low-frequency field",
            "airlight_range_per_channel": [0.8, 1.0],
        },
    },
    "lowlight": {"gamma_range": [1.8, 2.6], "noise_std": 0.01},
    "jpeg": {"quality": 30, "codec": "PIL"},
}


HAZE_MODELS = ("uniform", "depth", "mixed")


def _synthetic_depth(height: int, width: int, generator: torch.Generator) -> torch.Tensor:
    """Smooth pseudo-depth in [0.1, 1]: far (1) at the top, near at the bottom."""
    ramp_weight = 0.4 + 0.5 * torch.rand((), generator=generator)
    ramp = torch.linspace(1.0, 0.0, height).view(height, 1).expand(height, width)
    field = torch.rand((1, 1, 4, 4), generator=generator)
    field = F.interpolate(field, size=(height, width), mode="bicubic", align_corners=True)[0, 0]
    depth = ramp_weight * ramp + (1 - ramp_weight) * field
    depth = (depth - depth.min()) / (depth.max() - depth.min()).clamp_min(1e-6)
    return 0.1 + 0.9 * depth


def _depth_haze(clean: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    height, width = clean.shape[-2:]
    atmosphere = 0.8 + 0.2 * torch.rand((3, 1, 1), generator=generator)
    beta = 0.6 + 1.4 * torch.rand((), generator=generator)
    transmission = torch.exp(-beta * _synthetic_depth(height, width, generator)).unsqueeze(0)
    return (clean * transmission + atmosphere * (1 - transmission)).clamp(0, 1)


def synthesize(
    clean: torch.Tensor,
    task: str,
    generator: torch.Generator,
    haze_model: str = "uniform",
) -> torch.Tensor:
    """Return the degraded input for ``clean`` (3, H, W) under ``task``.

    ``haze_model`` only affects ``dehaze``; the default reproduces the
    historical protocol bit for bit.

    For SR tasks the output is (3, H // s, W // s); otherwise it matches
    ``clean``'s shape. Random draws come only from ``generator``.
    """
    if task not in TASK_SCALES:
        raise ValueError(f"unknown task: {task}")
    if clean.dim() != 3 or clean.size(0) != 3:
        raise ValueError(f"expected a (3, H, W) image; got {tuple(clean.shape)}")
    height, width = clean.shape[-2:]
    if task.startswith("sr"):
        scale = TASK_SCALES[task]
        return F.interpolate(
            clean.unsqueeze(0),
            size=(height // scale, width // scale),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).squeeze(0).clamp(0, 1)
    if task.startswith("denoise"):
        sigma = int(task.removeprefix("denoise"))
        noise = torch.randn(clean.shape, generator=generator)
        return (clean + noise * (sigma / 255.0)).clamp(0, 1)
    if task == "derain":
        return (clean + 0.3 * _make_rain_layer(clean, generator)).clamp(0, 1)
    if task == "desnow":
        flakes = (torch.rand((1, height, width), generator=generator) > 0.995).to(clean.dtype)
        flakes = F.max_pool2d(flakes.unsqueeze(0), kernel_size=3, stride=1, padding=1)
        return clean * (1 - 0.75 * flakes[0]) + 0.75 * flakes[0]
    if haze_model not in HAZE_MODELS:
        raise ValueError(f"haze_model must be one of {HAZE_MODELS}; got {haze_model!r}")
    if task == "dehaze" and haze_model != "uniform":
        if haze_model == "depth" or bool(torch.rand((), generator=generator) < 0.5):
            return _depth_haze(clean, generator)
    if task == "dehaze":
        atmosphere = 0.8 + 0.2 * torch.rand((3, 1, 1), generator=generator)
        transmission = 0.65 + 0.25 * torch.rand((), generator=generator)
        return clean * transmission + atmosphere * (1 - transmission)
    if task == "lowlight":
        gamma = 1.8 + 0.8 * float(torch.rand((), generator=generator))
        low_quality = clean.clamp_min(1e-6).pow(gamma)
        return (low_quality + torch.randn(clean.shape, generator=generator) * 0.01).clamp(0, 1)
    # jpeg
    jpeg_pixels = clean.mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    buffer = io.BytesIO()
    Image.frombytes("RGB", (width, height), bytes(jpeg_pixels.untyped_storage())).save(
        buffer, format="JPEG", quality=30
    )
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        jpeg = torch.frombuffer(
            bytearray(compressed.convert("RGB").tobytes()), dtype=torch.uint8
        )
    return jpeg.view(height, width, 3).permute(2, 0, 1).contiguous().to(torch.float32).div_(255)
