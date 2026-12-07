# Random Gaussian noise is a control: it does not use detector gradients.
from __future__ import annotations

from typing import Optional

import torch


def gaussian_noise_baseline(
    x: torch.Tensor,
    target_snr_db: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    # SNR = 10*log10(signal energy / noise energy). Scale Gaussian samples
    # to the corresponding expected energy, independently for each waveform.
    # Random realization can shift the achieved SNR.
    signal_power = (x**2).sum(dim=-1, keepdim=True)
    noise_power = signal_power / (10 ** (target_snr_db / 10))
    noise_std = torch.sqrt(noise_power / x.shape[-1])
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return x + noise * noise_std
