## Rejestr ataków zapewnia wszystkim ten sam interfejs.
## Importujemy moduły, a funkcje pomocnicze są rozwiązywane dopiero podczas uruchamiania ataku.
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from src.attacks import cw, fgsm, noise, pgd

ModelFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class AttackRegistration:
    budget_name: str                    ## Parametr CLI, z którego pochodzą wartości budżetu.
    run: Callable[..., torch.Tensor]    ## Funkcja uruchamiająca atak i zwracająca zaburzone wejście.
    waveform_only: bool = False         ## Waveform_only zapobiega traktowaniu cech mel jak audio przez biblioteki.


def _run_fgsm(model, x, labels, budget, target, alpha, steps, domain):
    return fgsm.fgsm_attack(model, x, labels, budget, target, domain=domain)


def _run_pgd(model, x, labels, budget, target, alpha, steps, domain):
    return pgd.pgd_attack(model, x, labels, budget, alpha, steps, target, domain=domain)


def _run_cw(model, x, labels, budget, target, alpha, steps, domain):
    return cw.cw_l2_attack( model, x, target, c=budget, steps=steps, domain=domain).x_adv


def _run_noise(model, x, labels, budget, target, alpha, steps, domain):
    return noise.gaussian_noise_baseline(x, budget)


ATTACK_REGISTRY = {
    "fgsm": AttackRegistration("epsilon", _run_fgsm),
    "pgd": AttackRegistration("epsilon", _run_pgd),
    "cw": AttackRegistration("c", _run_cw),
    "noise_baseline": AttackRegistration("snr_db_target", _run_noise, waveform_only=True),
}
