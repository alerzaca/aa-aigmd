## Interfejs dla przestrzeni ataku: audio (waveform) i spektrogram mel.

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch


class AttackDomain(Protocol):
    ## Atak może zmieniać próbki audio [partia, próbki] albo cechy mel [partia, pasma, ramki]. 
    ## Model ataku przyjmuje tę samą postać danych, którą atak modyfikuje. 

    ## Ogranicz każdą składową zmiany względem oryginału do [-epsilon, epsilon].
    def project_linf(self, candidate: torch.Tensor, original: torch.Tensor, epsilon: float) -> torch.Tensor: ...

    def to_optimizer_space(self, value: torch.Tensor) -> torch.Tensor: ...

    def from_optimizer_space(self, value: torch.Tensor) -> torch.Tensor: ...

    ## Zwróć sumę kwadratów zmian osobno dla każdego elementu partii.
    def distance_l2(self, original: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor: ...

    ## Zamień reprezentację ataku na audio do odsłuchu, zapisu lub oceny pełnym detektorem.
    def to_waveform(self, value: torch.Tensor) -> torch.Tensor: ...


class _DirectAttackDomain:
    def project_linf(self, candidate: torch.Tensor, original: torch.Tensor, epsilon: float) -> torch.Tensor:
        ## Ogranicz zmianę każdej składowej, nie ograniczając wartości wejścia.
        delta = (candidate - original).clamp(-epsilon, epsilon)
        return original + delta

    def to_optimizer_space(self, value: torch.Tensor) -> torch.Tensor:
        return value

    def from_optimizer_space(self, value: torch.Tensor) -> torch.Tensor:
        return value

    def distance_l2(self, original: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        ## Zwróć sumę kwadratów zmian osobno dla każdego elementu partii, bez pierwiastka i uśredniania.
        return ((candidate - original) ** 2).flatten(1).sum(dim=1)


@dataclass(frozen=True)
class WaveformDomain(_DirectAttackDomain):
    def to_waveform(self, value: torch.Tensor) -> torch.Tensor:
        return value


@dataclass(frozen=True)
class MelSpectrogramDomain(_DirectAttackDomain):
    ## Epsilon dotyczy znormalizowanych cech log-mel, nie amplitud próbek.
    reconstruct: Callable[[torch.Tensor], torch.Tensor]

    def to_waveform(self, value: torch.Tensor) -> torch.Tensor:
        ## Zamień zaatakowane cechy na audio do końcowej oceny.
        return self.reconstruct(value)
