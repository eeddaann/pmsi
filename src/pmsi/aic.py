"""Modular Akaike Information Criterion (AIC) computations for PMSI."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

SUPPORTED_LIKELIHOODS = ("gaussian", "bernoulli", "laplace", "poisson", "negative_binomial")


def compute_aic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_mask: np.ndarray,
    n_params: int,
    *,
    likelihood: str = "gaussian",
    eps: float = 1e-12,
) -> float:
    """Compute penalized AIC on masked evaluation entries ``eval_mask``.

    Implements Paper Eq. (1) for ``bernoulli`` and Eq. (4) for ``gaussian``, plus
    modular extensions discussed in the paper for ``laplace``, ``poisson``, and
    ``negative_binomial`` outcomes.

    Parameters
    ----------
    y_true :
        Ground-truth values of shape ``(n_samples, n_steps)``.
    y_pred :
        Predicted / imputed values of shape ``(n_samples, n_steps)``.
    eval_mask :
        Boolean array of shape ``(n_samples, n_steps)`` marking held-out positions.
    n_params :
        Number of kernel bandwidth parameters (``q + 1``).
    likelihood :
        One of ``"gaussian"``, ``"bernoulli"``, ``"laplace"``, ``"poisson"``,
        or ``"negative_binomial"``.
    eps :
        Numerical stability floor.
    """
    if likelihood not in SUPPORTED_LIKELIHOODS:
        raise ValueError(f"Unsupported likelihood '{likelihood}'. Expected one of {SUPPORTED_LIKELIHOODS}.")

    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    mask = np.asarray(eval_mask, dtype=bool) & ~np.isnan(y_t) & ~np.isnan(y_p)

    if y_t.shape != y_p.shape or y_t.shape != mask.shape:
        raise ValueError("y_true, y_pred, and eval_mask must have identical shapes.")

    if not np.any(mask):
        return float("inf")

    k_penalty = 2.0 * float(n_params)

    if likelihood == "gaussian":
        # Paper Eq. (4): 2(q'+1) + sum_i n_i * ln(RSS_i / n_i)
        total_nll = 0.0
        for i in range(y_t.shape[0]):
            m_i = mask[i]
            n_i = int(np.sum(m_i))
            if n_i == 0:
                continue
            residuals = y_p[i, m_i] - y_t[i, m_i]
            rss_i = max(float(np.sum(residuals * residuals)), eps)
            total_nll += float(n_i) * np.log(rss_i / float(n_i))
        return float(k_penalty + total_nll)

    if likelihood == "bernoulli":
        # Paper Eq. (1): 2(q+1) - 2 * sum [y*ln(p) + (1-y)*ln(1-p)]
        y_vals = np.clip(y_t[mask], 0.0, 1.0)
        p_vals = np.clip(y_p[mask], 1e-6, 1.0 - 1e-6)
        ll = float(np.sum(y_vals * np.log(p_vals) + (1.0 - y_vals) * np.log(1.0 - p_vals)))
        return float(k_penalty - 2.0 * ll)

    if likelihood == "laplace":
        # Laplace MLE scale b_i = MAE_i -> -2*ll = 2*n_i*ln(2*e*MAE_i); constant 2*ln(2e) dropped per series?
        # Keep 2*n_i*(1 + ln(2*b_i)) so scale across models with identical eval sets is exact.
        total_term = 0.0
        for i in range(y_t.shape[0]):
            m_i = mask[i]
            n_i = int(np.sum(m_i))
            if n_i == 0:
                continue
            mae_i = max(float(np.mean(np.abs(y_p[i, m_i] - y_t[i, m_i]))), eps)
            total_term += 2.0 * float(n_i) * (1.0 + np.log(2.0 * mae_i))
        return float(k_penalty + total_term)

    if likelihood == "poisson":
        y_vals = np.clip(y_t[mask], 0.0, None)
        lam = np.clip(y_p[mask], 1e-6, None)
        ll = float(np.sum(y_vals * np.log(lam) - lam - gammaln(y_vals + 1.0)))
        return float(k_penalty - 2.0 * ll)

    # negative_binomial with method-of-moments dispersion estimate
    y_vals = np.clip(y_t[mask], 0.0, None)
    mu = np.clip(y_p[mask], 1e-6, None)
    excess_var = float(np.mean((y_vals - mu) ** 2 - mu))
    mean_mu_sq = max(float(np.mean(mu * mu)), 1e-6)
    alpha = max(excess_var / mean_mu_sq, 1e-4)
    r = 1.0 / alpha
    ll = float(
        np.sum(
            gammaln(y_vals + r)
            - gammaln(r)
            - gammaln(y_vals + 1.0)
            + r * np.log(r / (r + mu))
            + y_vals * np.log(mu / (r + mu))
        )
    )
    return float(k_penalty - 2.0 * ll)
