## Rejestr ataków zapewnia wszystkim ten sam interfejs.
## Importujemy moduły, a funkcje pomocnicze są rozwiązywane dopiero podczas uruchamiania ataku.
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

from src.attacks import cw, fgsm, noise, pgd

ModelFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class AttackStep:
    step: int
    target_logit: float
    target_margin: float
    loss: float
    perturbation_l2: float
    perturbation_linf: float
    target_reached: bool


StepCallback = Callable[[AttackStep], None]


def record_step(
    callback: StepCallback,
    step: int,
    logits: torch.Tensor,
    loss: torch.Tensor,
    candidate: torch.Tensor,
    original: torch.Tensor,
    target_label: int,
) -> None:
    if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] < 2:
        raise ValueError("Trajectory recording requires one input and at least two classes")
    if not 0 <= target_label < logits.shape[1]:
        raise ValueError("Target label is outside the classifier output")
    with torch.no_grad():
        scores = logits[0].detach()
        target_logit = scores[target_label]
        other = torch.cat((scores[:target_label], scores[target_label + 1:])).max()
        delta = (candidate.detach() - original).flatten()
        values = torch.stack(
            (target_logit, target_logit - other, loss.detach(),
             torch.linalg.vector_norm(delta), delta.abs().max())
        ).cpu().tolist()
        reached = scores.argmax().item() == target_label
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Non-finite trajectory value at step {step}")
    target_value, margin, loss_value, l2, linf = values
    callback(AttackStep(step, target_value, margin, loss_value, l2, linf, reached))


@dataclass(frozen=True)
class AttackRegistration:
    budget_name: str                    ## Parametr CLI, z którego pochodzą wartości budżetu.
    run: Callable[..., torch.Tensor]    ## Funkcja uruchamiająca atak i zwracająca zaburzone wejście.
    waveform_only: bool = False         ## Waveform_only zapobiega traktowaniu cech mel jak audio przez biblioteki.


def _run_fgsm(model, x, labels, budget, target, alpha, steps, domain):
    return fgsm.fgsm_attack(model, x, labels, budget, target, domain=domain)


def _run_pgd(model, x, labels, budget, target, alpha, steps, domain, step_callback=None):
    return pgd.pgd_attack(
        model, x, labels, budget, alpha, steps, target, domain=domain, step_callback=step_callback
    )


def _run_cw(model, x, labels, budget, target, alpha, steps, domain, step_callback=None):
    return cw.cw_l2_attack(
        model, x, target, c=budget, steps=steps, domain=domain, step_callback=step_callback
    ).x_adv


def _run_noise(model, x, labels, budget, target, alpha, steps, domain):
    return noise.gaussian_noise_baseline(x, budget)


ATTACK_REGISTRY = {
    "fgsm": AttackRegistration("epsilon", _run_fgsm),
    "pgd": AttackRegistration("epsilon", _run_pgd),
    "cw": AttackRegistration("c", _run_cw),
    "noise_baseline": AttackRegistration("snr_db_target", _run_noise, waveform_only=True),
}
