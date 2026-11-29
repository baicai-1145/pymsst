"""Training must accept the architecture variants without any CUDA-fused assumptions."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from pymsst.training import SeparationLightningModule, compute_loss


def _write_wav(path: Path, *, frames: int = 512, channels: int = 2, sample_rate: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.linspace(-0.4, 0.4, num=frames * channels, dtype=np.float32).reshape(frames, channels)
    pcm = np.clip(values * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _write_musdb_track(root: Path, name: str = "Song A") -> None:
    for stem in ("mixture", "vocals", "bass", "drums", "other"):
        _write_wav(root / "train" / name / f"{stem}.wav")


def _variant_config(variant: str) -> dict:
    return {
        "audio": {
            "chunk_size": 256,
            "dim_f": 32,
            "dim_t": 16,
            "hop_length": 16,
            "n_fft": 64,
            "num_channels": 2,
            "sample_rate": 44100,
            "min_mean_abs": 0.0,
        },
        "model": {
            "dim": 16,
            "depth": 6,
            "stereo": True,
            "num_stems": 1,
            "time_transformer_depth": 1,
            "freq_transformer_depth": 1,
            "dim_head": 8,
            "heads": 2,
            "attn_dropout": 0.0,
            "ff_dropout": 0.0,
            "flash_attn": False,
            "stft_n_fft": 64,
            "stft_hop_length": 16,
            "stft_win_length": 64,
            "stft_normalized": False,
            "freqs_per_bands": [8, 8, 8, 9],
            "mask_estimator_depth": 1,
            "mlp_expansion_factor": 2,
            "variant": variant,
        },
        "training": {
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "grad_clip": 0,
            "instruments": ["vocals", "bass", "drums", "other"],
            "lr": 1.0e-4,
            "target_instrument": "vocals",
            "num_epochs": 1,
            "num_steps": 1,
            "q": 0.95,
            "coarse_loss_clip": True,
            "optimizer": "adam",
            "use_amp": False,
        },
        "inference": {"batch_size": 1, "dim_t": 16, "num_overlap": 2},
    }


@pytest.mark.parametrize("variant", ["static_stride", "hourglass_fast", "patch_ffn", "patch_ffn_fast"])
def test_lightning_module_trains_a_variant_from_config(tmp_path: Path, variant: str):
    config_path = tmp_path / f"{variant}.yaml"
    config_path.write_text(yaml.safe_dump(_variant_config(variant)), encoding="utf-8")

    module = SeparationLightningModule(model_type="bs_roformer", config_path=config_path)
    mixture = torch.randn(1, 2, 256)
    target = torch.randn(1, 2, 256)

    prediction = module(mixture)
    loss = compute_loss(prediction, target, loss_name="masked_loss")
    loss.backward()

    assert module.model_variant == variant
    assert module.fused_kernel_backend == "off"
    assert module.config.model["variant"] == variant
    assert prediction.shape == target.shape
    assert torch.isfinite(loss)


def test_lightning_module_trains_mel_band_roformer_variant(tmp_path: Path):
    payload = _variant_config("patch_ffn")
    payload["model"].pop("freqs_per_bands")
    payload["model"]["num_bands"] = 8
    config_path = tmp_path / "mel_patch_ffn.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    module = SeparationLightningModule(model_type="mel_band_roformer", config_path=config_path)
    mixture = torch.randn(1, 2, 256)
    target = torch.randn(1, 2, 256)

    prediction = module(mixture)
    loss = compute_loss(prediction, target, loss_name="masked_loss")
    loss.backward()

    assert module.model_variant == "patch_ffn"
    assert module.fused_kernel_backend == "off"
    assert prediction.shape == target.shape
    assert torch.isfinite(loss)


def test_cli_variant_flag_overrides_config(tmp_path: Path):
    from pymsst.cli import main

    config_path = tmp_path / "config.yaml"
    payload = _variant_config("baseline")
    payload["model"].pop("variant")
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    results = tmp_path / "runs"
    _write_musdb_track(tmp_path / "musdb")

    status = main(
        [
            "train",
            "--model-type",
            "bs_roformer",
            "--config-path",
            str(config_path),
            "--data-root",
            str(tmp_path / "musdb"),
            "--results-path",
            str(results),
            "--variant",
            "pool_kv",
            "--max-epochs",
            "0",
            "--val-tracks",
            "0",
            "--num-workers",
            "0",
        ]
    )

    assert status == 0
