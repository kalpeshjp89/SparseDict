"""data.degradations.synthesize must reproduce the pre-refactor training
degradations bit-for-bit, so runs before and after the refactor see the same
inputs for the same seed."""

from __future__ import annotations

import io

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from data.degradations import DEGRADATION_PARAMETERS, TASK_SCALES, synthesize
from data.micro_loader import _make_rain_layer


def _legacy_degrade(clean: torch.Tensor, task: str, generator: torch.Generator) -> torch.Tensor:
    """Verbatim copy of the inline branch in UniversalRestorationDataset._load_sample
    at commit ccee569 (square patches of side ``target_size``)."""
    target_size = clean.shape[-1]
    scale = TASK_SCALES[task]
    if task.startswith("sr"):
        low_quality = F.interpolate(
            clean.unsqueeze(0),
            size=(target_size // scale, target_size // scale),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).squeeze(0).clamp(0, 1)
    elif task.startswith("denoise"):
        sigma = int(task.removeprefix("denoise"))
        noise = torch.randn(clean.shape, generator=generator)
        low_quality = (clean + noise * (sigma / 255.0)).clamp(0, 1)
    elif task == "derain":
        low_quality = (clean + 0.3 * _make_rain_layer(clean, generator)).clamp(0, 1)
    elif task == "desnow":
        flakes = (
            torch.rand((1, target_size, target_size), generator=generator) > 0.995
        ).to(clean.dtype)
        flakes = F.max_pool2d(flakes.unsqueeze(0), kernel_size=3, stride=1, padding=1)
        low_quality = clean * (1 - 0.75 * flakes[0]) + 0.75 * flakes[0]
    elif task == "dehaze":
        atmosphere = 0.8 + 0.2 * torch.rand((3, 1, 1), generator=generator)
        transmission = 0.65 + 0.25 * torch.rand((), generator=generator)
        low_quality = clean * transmission + atmosphere * (1 - transmission)
    elif task == "lowlight":
        gamma = 1.8 + 0.8 * float(torch.rand((), generator=generator))
        low_quality = clean.clamp_min(1e-6).pow(gamma)
        low_quality = (low_quality + torch.randn(clean.shape, generator=generator) * 0.01).clamp(0, 1)
    else:
        jpeg_pixels = clean.mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
        buffer = io.BytesIO()
        Image.frombytes("RGB", (target_size, target_size), bytes(jpeg_pixels.untyped_storage())).save(
            buffer, format="JPEG", quality=30
        )
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            jpeg = torch.frombuffer(bytearray(compressed.convert("RGB").tobytes()), dtype=torch.uint8)
        low_quality = jpeg.view(target_size, target_size, 3).permute(2, 0, 1).contiguous().to(torch.float32).div_(255)
    return low_quality


@pytest.mark.parametrize("task", sorted(TASK_SCALES))
@pytest.mark.parametrize("seed", [0, 7, 2027])
def test_synthesize_matches_legacy_training_degradation(task: str, seed: int) -> None:
    clean = torch.rand((3, 48, 48), generator=torch.Generator().manual_seed(seed + 99))
    legacy = _legacy_degrade(clean, task, torch.Generator().manual_seed(seed))
    shared = synthesize(clean, task, torch.Generator().manual_seed(seed))
    assert legacy.shape == shared.shape
    assert torch.equal(legacy, shared)


@pytest.mark.parametrize("task", sorted(TASK_SCALES))
def test_synthesize_handles_non_square_images(task: str) -> None:
    clean = torch.rand((3, 36, 60), generator=torch.Generator().manual_seed(1))
    out = synthesize(clean, task, torch.Generator().manual_seed(1))
    scale = TASK_SCALES[task]
    assert out.shape == (3, 36 // scale, 60 // scale)
    assert torch.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1


def test_synthesize_is_deterministic_per_seed_and_varies_across_seeds() -> None:
    clean = torch.rand((3, 32, 32), generator=torch.Generator().manual_seed(3))
    first = synthesize(clean, "dehaze", torch.Generator().manual_seed(5))
    again = synthesize(clean, "dehaze", torch.Generator().manual_seed(5))
    other = synthesize(clean, "dehaze", torch.Generator().manual_seed(6))
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_synthesize_rejects_unknown_task_and_bad_shape() -> None:
    with pytest.raises(ValueError):
        synthesize(torch.rand(3, 8, 8), "deblur", torch.Generator())
    with pytest.raises(ValueError):
        synthesize(torch.rand(1, 8, 8), "jpeg", torch.Generator())


def test_parameters_cover_every_task_family() -> None:
    families = {task.rstrip("0123456789") for task in TASK_SCALES}
    assert families == set(DEGRADATION_PARAMETERS)
