## Shared audio decoding interface.
## Any additional crop/pad rules belong to each detector adapter.

from __future__ import annotations

import sys
from typing import Optional

import librosa
import torch
import torchaudio


def load_audio(path: str, target_sr: Optional[int] = None) -> tuple[torch.Tensor, int]:
    ## Load at the original rate and warn if it differs from the detector's default rate
    ## Decode and average channels to mono
    waveform, sample_rate = librosa.load(path, sr=None, mono=True)

    if target_sr is not None and target_sr != sample_rate:
        print(
            f"WARNING: {path} has sample rate {sample_rate} Hz, but the detector expects {target_sr} Hz. Processing without resampling.",
            file=sys.stderr,
            flush=True,
        )

    return torch.from_numpy(waveform).float(), sample_rate


def resample_audio(waveform: torch.Tensor, sample_rate: int, target_sr: int) -> torch.Tensor:
    ## Explicitly resample a waveform when preparing a different dataset.
    return torchaudio.functional.resample(waveform, sample_rate, target_sr)


def normalize_std(waveform: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ## Match SONICS' NumPy population std (ddof=0), without subtracting the mean.
    ## Keep it in autograd: waveform gradients must pass through this scaling.
    return waveform / waveform.std(correction=0).clamp_min(eps)
