"""Two-layer AIC bandwidth and periodicity-dimensionality optimizer."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from .config import ScaleEvaluation


def optimize_stddevs(
    objective_fn: Callable[[np.ndarray], float],
    n_dims: int,
    *,
    sigma_bounds: tuple[float, float] = (0.1, 5.0),
    optimizer: str = "scipy",
    max_evals: int = 60,
    seed: int = 42,
) -> tuple[tuple[float, ...], float, int]:
    """Minimize ``objective_fn`` over kernel standard deviations in ``sigma_bounds``.

    Parameters
    ----------
    objective_fn :
        Function taking a 1D ``np.ndarray`` of length ``n_dims`` and returning scalar AIC.
    n_dims :
        Number of kernel bandwidth dimensions (``q + 1``).
    sigma_bounds :
        ``(min_sigma, max_sigma)`` search interval.
    optimizer :
        ``"scipy"`` (deterministic multi-start Powell) or ``"optuna"`` (TPE).
    max_evals :
        Evaluation budget for this periodicity scale.
    seed :
        Random seed for initial sampling / TPE.

    Returns
    -------
    best_stddevs, best_loss, n_evals
    """
    lo, hi = float(sigma_bounds[0]), float(sigma_bounds[1])
    if lo <= 0.0 or hi <= lo:
        raise ValueError(f"Invalid sigma_bounds {sigma_bounds}; require 0 < lo < hi.")
    if n_dims < 1:
        raise ValueError(f"n_dims must be >= 1, got {n_dims}.")

    budget = max(5, int(max_evals))

    if optimizer == "optuna":
        return _optimize_optuna(objective_fn, n_dims, lo, hi, budget, seed)
    if optimizer == "scipy":
        return _optimize_scipy(objective_fn, n_dims, lo, hi, budget, seed)
    raise ValueError(f"Unsupported optimizer '{optimizer}'. Expected 'scipy' or 'optuna'.")


def _optimize_scipy(
    objective_fn: Callable[[np.ndarray], float],
    n_dims: int,
    lo: float,
    hi: float,
    budget: int,
    seed: int,
) -> tuple[tuple[float, ...], float, int]:
    """Deterministic multi-start bounded Powell optimization."""
    rng = np.random.default_rng(seed)

    best_x = np.full(n_dims, 1.0, dtype=np.float64)
    best_loss = float("inf")
    eval_count = 0

    def tracked_eval(x: np.ndarray) -> float:
        nonlocal best_x, best_loss, eval_count
        clipped = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
        val = float(objective_fn(clipped))
        if not np.isfinite(val):
            val = 1e30
        eval_count += 1
        if val < best_loss:
            best_loss = val
            best_x = clipped.copy()
        return val

    # Deterministic anchor starts + log-uniform stratified exploration
    anchors = [
        np.full(n_dims, np.clip(0.25, lo, hi)),
        np.full(n_dims, np.clip(0.75, lo, hi)),
        np.full(n_dims, np.clip(1.5, lo, hi)),
        np.full(n_dims, np.clip(3.0, lo, hi)),
    ]
    if n_dims >= 2:
        anchors.append(np.array([np.clip(2.0 if i == 0 else 0.4, lo, hi) for i in range(n_dims)]))
        anchors.append(np.array([np.clip(0.4 if i == 0 else 2.0, lo, hi) for i in range(n_dims)]))

    n_init = min(max(6, 4 * n_dims), max(4, budget // 2))
    init_points: list[np.ndarray] = list(anchors[:n_init])
    log_lo, log_hi = np.log(lo), np.log(hi)
    while len(init_points) < n_init:
        init_points.append(np.exp(rng.uniform(log_lo, log_hi, size=n_dims)))

    scored_inits: list[tuple[float, np.ndarray]] = []
    for pt in init_points:
        if eval_count >= budget:
            break
        loss = tracked_eval(pt)
        scored_inits.append((loss, pt))

    scored_inits.sort(key=lambda item: item[0])
    remaining = budget - eval_count
    if remaining >= 4 and scored_inits:
        # Run local Powell refinement from the top 1-2 distinct initial candidates
        starts = [scored_inits[0][1]]
        for _, pt in scored_inits[1:]:
            if np.linalg.norm(pt - starts[0]) > 0.25:
                starts.append(pt)
                break

        per_start = max(4, remaining // len(starts))
        bounds = [(lo, hi)] * n_dims
        for start in starts:
            if eval_count >= budget:
                break
            max_local = min(per_start, budget - eval_count)
            if max_local < 3:
                break
            minimize(
                tracked_eval,
                start,
                method="Powell",
                bounds=bounds,
                options={"maxfev": max_local, "xtol": 2e-2, "ftol": 1e-3},
            )

    return tuple(float(v) for v in best_x), float(best_loss), eval_count


def _optimize_optuna(
    objective_fn: Callable[[np.ndarray], float],
    n_dims: int,
    lo: float,
    hi: float,
    budget: int,
    seed: int,
) -> tuple[tuple[float, ...], float, int]:
    """Optional Optuna TPE optimization backend."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "Optuna backend requested, but optuna is not installed. Install via `pip install pmsi[optuna]`."
        ) from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def optuna_obj(trial: optuna.Trial) -> float:
        vec = np.array([trial.suggest_float(f"sigma_{d}", lo, hi) for d in range(n_dims)], dtype=np.float64)
        val = float(objective_fn(vec))
        return val if np.isfinite(val) else 1e30

    study.optimize(optuna_obj, n_trials=budget, show_progress_bar=False)
    best_params = tuple(float(study.best_params[f"sigma_{d}"]) for d in range(n_dims))
    return best_params, float(study.best_value), len(study.trials)


def two_layer_aic_select(
    eval_fn_for_periods: Callable[[tuple[float, ...], np.ndarray], float],
    candidate_periods: Sequence[float],
    *,
    kernel_sizes_fn: Callable[[int], tuple[int, ...]],
    sigma_bounds: tuple[float, float] = (0.1, 5.0),
    optimizer: str = "scipy",
    max_evals: int = 60,
    seed: int = 42,
) -> tuple[tuple[float, ...], tuple[float, ...], list[ScaleEvaluation]]:
    """Run Paper Eq. (2)-(3) / Eq. (5)-(6) two-layer AIC minimization across dimensions.

    Uses greedy forward dimensionality selection over ``candidate_periods``:
    evaluates the 1D baseline ``()``, then tests each single period ``(P_k,)`` to find
    the strongest 1-period folding, then tests adding each remaining candidate period
    ``(P*_1, P_k)``, etc., keeping higher dimensions only when AIC strictly improves.
    """
    aic_table: list[ScaleEvaluation] = []
    eval_counter = 0

    def _eval_config(periods: tuple[float, ...]) -> ScaleEvaluation:
        nonlocal eval_counter
        n_dims = 1 + len(periods)

        def inner_obj(stddevs: np.ndarray, p: tuple[float, ...] = periods) -> float:
            return eval_fn_for_periods(p, stddevs)

        opt_stddevs, min_aic, n_used = optimize_stddevs(
            inner_obj,
            n_dims=n_dims,
            sigma_bounds=sigma_bounds,
            optimizer=optimizer,
            max_evals=max_evals,
            seed=seed + 101 * eval_counter,
        )
        eval_counter += 1
        entry = ScaleEvaluation(
            periods=periods,
            kernel_sizes=kernel_sizes_fn(n_dims),
            stddevs=opt_stddevs,
            aic=min_aic,
            n_evals=n_used,
        )
        aic_table.append(entry)
        return entry

    # 1D baseline (q = 0)
    best_eval = _eval_config(())
    remaining = [float(p) for p in candidate_periods]
    chosen: list[float] = []

    while remaining:
        step_best: ScaleEvaluation | None = None
        step_period: float | None = None
        for cand_p in remaining:
            trial_periods = (*chosen, cand_p)
            ev = _eval_config(trial_periods)
            if step_best is None or ev.aic < step_best.aic - 1e-9:
                step_best = ev
                step_period = cand_p

        if step_best is not None and step_best.aic < best_eval.aic - 1e-9:
            best_eval = step_best
            assert step_period is not None
            chosen.append(step_period)
            remaining.remove(step_period)
        else:
            break

    return best_eval.periods, best_eval.stddevs, aic_table
