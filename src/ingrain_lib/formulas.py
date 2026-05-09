"""All 14 memory-decay formulas: 9 classical + 5 innovations.

Each formula has signature `(FormulaInputs) -> float`. Output is the memory
strength M; ranges are formula-dependent but always non-negative.

Spec § 4.2 Panel B: 6 formulas appear in the main paper table; the other 8
are released in the library only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ingrain_lib.types import FormulaInputs


# ── 9 existing formulas ────────────────────────────────────────────────────

def _ingrain(fi: FormulaInputs) -> float:
    """Ingrain: M = R * ln(f+1) * exp(-t / (tau * D))"""
    if fi.R == 0:
        return 0.0
    D = max(fi.D, 0.01)
    f = max(fi.f, 1)
    return fi.R * math.log(f + 1) * math.exp(-fi.t / (fi.tau * D))


def _ebbinghaus(fi: FormulaInputs) -> float:
    """Ebbinghaus 1885: R = exp(-t/S), with S = tau * (1 + 0.5 * ln(f+1))."""
    f = max(fi.f, 1)
    S = fi.tau * (1.0 + 0.5 * math.log(f + 1))
    return fi.R * math.exp(-fi.t / max(S, 1e-9))


def _power_law(fi: FormulaInputs) -> float:
    """Wixted & Ebbesen 1991: M = a * t^(-b)."""
    D = max(fi.D, 0.01)
    f = max(fi.f, 1)
    if fi.t <= 0:
        return fi.R * math.log(f + 1)
    a = fi.R * math.log(f + 1)
    b = 1.0 / (fi.tau * D)
    return a * math.pow(max(fi.t, 0.1), -b)


def _actr(fi: FormulaInputs) -> float:
    """ACT-R: B = ln(n * t^(-d))."""
    f = max(fi.f, 1)
    if fi.t <= 0:
        return fi.R * math.log(f + 1)
    d = 0.5
    activation = math.log(f * math.pow(max(fi.t, 0.1), -d))
    normalized = max(0.0, (activation + 3.0) / 4.0)
    return fi.R * normalized


def _fsrs(fi: FormulaInputs) -> float:
    """FSRS 2023: R = (1 + t/9S)^(-0.5)."""
    f = max(fi.f, 1)
    factor = 19.0 / 81.0
    decay = 0.5
    S = fi.tau * math.pow(f, 0.4)
    if fi.t <= 0:
        return fi.R * math.log(f + 1)
    retention = math.pow(1 + factor * fi.t / max(S, 1e-9), -decay)
    return fi.R * math.log(f + 1) * retention


def _stanford(fi: FormulaInputs) -> float:
    """Park et al. 2023: weighted recency + relevance + density."""
    alpha, beta, gamma = 1.0, 1.0, 0.5
    recency = math.exp(-fi.t / fi.tau)
    return (alpha * recency + beta * fi.R + gamma * fi.D) / (alpha + beta + gamma)


def _fade_mem(fi: FormulaInputs) -> float:
    """FadeMem: I = alpha*rel + beta*freq + gamma*rec."""
    f = max(fi.f, 1)
    alpha, beta, gamma = 0.4, 0.3, 0.3
    relevance = fi.R * fi.D
    freq_term = math.log(f + 1) / math.log(10)
    recency = math.exp(-fi.t / fi.tau)
    return alpha * relevance + beta * freq_term + gamma * recency


def _bayesian(fi: FormulaInputs) -> float:
    """Anderson 1990: posterior ~ prior * likelihood * decay."""
    f = max(fi.f, 1)
    D = max(fi.D, 0.01)
    prior = 0.5
    likelihood = fi.R * (1.0 - math.exp(-f * 0.5))
    decay_prior = math.exp(-fi.t / (fi.tau * D))
    num = prior * likelihood * decay_prior
    den = num + ((1 - prior) * (1 - likelihood) * (1 - decay_prior) + 0.001)
    posterior = num / den
    return max(0.0, min(1.5, posterior * math.log(f + 1)))


def _hebbian(fi: FormulaInputs) -> float:
    """Hebb 1949: w = w0 * (1 + eta*f) * exp(-lambda*t)."""
    f = max(fi.f, 1)
    eta = 0.3
    return fi.R * (1.0 + eta * f) * math.exp(-fi.t / fi.tau)


# ── 5 innovation formulas ──────────────────────────────────────────────────

def _ingrain_bayesian(fi: FormulaInputs) -> float:
    """Bayesian posterior * Ingrain decay magnitude."""
    if fi.R == 0:
        return 0.0
    D = max(fi.D, 0.01)
    f = max(fi.f, 1)
    prior = 0.5
    likelihood = fi.R * (1.0 - math.exp(-f * 0.5))
    decay_prior = math.exp(-fi.t / (fi.tau * D))
    num = prior * likelihood * decay_prior
    den = num + ((1 - prior) * (1 - likelihood) * (1 - decay_prior) + 0.001)
    posterior = num / den
    return posterior * math.log(f + 1) * math.exp(-fi.t / (fi.tau * D))


def _power_ingrain(fi: FormulaInputs) -> float:
    """Power-law tail + Ingrain structure."""
    if fi.R == 0:
        return 0.0
    D = max(fi.D, 0.01)
    f = max(fi.f, 1)
    if fi.t <= 0:
        return fi.R * math.log(f + 1)
    b = 1.0 / (fi.tau * D)
    return fi.R * math.log(f + 1) * math.pow(max(fi.t, 0.1), -b)


def _actr_density(fi: FormulaInputs) -> float:
    """Sum-of-traces ACT-R activation with density modulation."""
    D = max(fi.D, 0.01)
    f = max(fi.f, 1)
    if fi.t <= 0:
        return fi.R * math.log(f + 1) * D
    d = 0.5
    trace_sum = 0.0
    for j in range(f):
        trace_age = max(0.1, fi.t - j * (fi.t / f))
        trace_sum += math.pow(trace_age, -d)
    activation = math.log(max(0.001, trace_sum))
    normalized = max(0.0, (activation + 3.0) / 4.0)
    return fi.R * normalized * D


def _adaptive_tau(fi: FormulaInputs) -> float:
    """tau adapts per-memory: tau_eff = tau * (1 + 0.2*f) * D."""
    if fi.R == 0:
        return 0.0
    D = max(fi.D, 0.01)
    f = max(fi.f, 1)
    tau_eff = fi.tau * (1.0 + 0.2 * f) * D
    return fi.R * math.log(f + 1) * math.exp(-fi.t / tau_eff)


def _ensemble(fi: FormulaInputs) -> float:
    """max(Ingrain, Power-Ingrain, Bayesian)."""
    return max(_ingrain(fi), _power_ingrain(fi), _bayesian(fi))


# ── Registry ───────────────────────────────────────────────────────────────

FORMULAS = {
    "ingrain": _ingrain,
    "ebbinghaus": _ebbinghaus,
    "powerlaw": _power_law,
    "actr": _actr,
    "fsrs": _fsrs,
    "stanford": _stanford,
    "fadeMem": _fade_mem,
    "bayesian": _bayesian,
    "hebbian": _hebbian,
    "ingrain-bayesian": _ingrain_bayesian,
    "power-ingrain": _power_ingrain,
    "actr-density": _actr_density,
    "adaptive-tau": _adaptive_tau,
    "ensemble": _ensemble,
}


FORMULA_INFO = {
    "ingrain":         {"id": "ingrain",         "name": "Ingrain",          "expression": "M = R*ln(f+1)*e^(-t/τD)",       "type": "existing"},
    "ebbinghaus":      {"id": "ebbinghaus",      "name": "Ebbinghaus",       "expression": "R = e^(-t/S)",                  "type": "existing"},
    "powerlaw":        {"id": "powerlaw",        "name": "Power-Law",        "expression": "M = a*t^(-b)",                  "type": "existing"},
    "actr":            {"id": "actr",            "name": "ACT-R",            "expression": "B = ln(n*t^(-d))",              "type": "existing"},
    "fsrs":            {"id": "fsrs",            "name": "FSRS",             "expression": "R = (1+t/9S)^(-0.5)",           "type": "existing"},
    "stanford":        {"id": "stanford",        "name": "Stanford",         "expression": "α*rec + β*imp + γ*rel",         "type": "existing"},
    "fadeMem":         {"id": "fadeMem",         "name": "FadeMem",          "expression": "α*rel + β*freq + γ*rec",        "type": "existing"},
    "bayesian":        {"id": "bayesian",        "name": "Bayesian",         "expression": "P ∝ prior*like*decay",          "type": "existing"},
    "hebbian":         {"id": "hebbian",         "name": "Hebbian",          "expression": "w = w0*(1+ηf)*e^(-λt)",         "type": "existing"},
    "ingrain-bayesian":{"id": "ingrain-bayesian","name": "Ingrain-Bayesian", "expression": "posterior * Ingrain",           "type": "innovation"},
    "power-ingrain":   {"id": "power-ingrain",   "name": "Power-Ingrain",    "expression": "R*ln(f+1)*t^(-1/τD)",           "type": "innovation"},
    "actr-density":    {"id": "actr-density",    "name": "ACT-R+Density",    "expression": "ln(Σt_j^(-d)) * D",             "type": "innovation"},
    "adaptive-tau":    {"id": "adaptive-tau",    "name": "Adaptive-τ",       "expression": "τ_eff = τ*(1+0.2f)*D",          "type": "innovation"},
    "ensemble":        {"id": "ensemble",        "name": "Ensemble",         "expression": "max(ingrain, power, bayesian)", "type": "innovation"},
}


def get_formula(name: str):
    if name not in FORMULAS:
        raise ValueError(
            f"Unknown formula: {name!r}. Available: {sorted(FORMULAS.keys())}"
        )
    return FORMULAS[name]


@dataclass
class FormulaRegistry:
    """Iterable view of all formulas (for benchmark runners)."""

    def all(self) -> list:
        return list(FORMULA_INFO.values())

    def by_type(self, type_: str) -> list:
        return [info for info in FORMULA_INFO.values() if info["type"] == type_]
