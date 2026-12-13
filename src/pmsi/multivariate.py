"""AIC-gated multivariate cross-feature residual coupling for PMSI."""

from __future__ import annotations

import numpy as np

from .aic import compute_aic
from .config import CrossFeatureFitResult, FeatureFitResult
from .kernel import masked_gaussian_convolve_batch

_RIDGE_ALPHAS = (1.0, 10.0, 50.0, 200.0, 1000.0)


def build_companion_features(
    X_masked_3d: np.ndarray,
    X_temp_3d: np.ndarray,
    X_smooth_3d: np.ndarray,
    companion_indices: tuple[int, ...],
    companion_means: tuple[float, ...],
    companion_stds: tuple[float, ...],
) -> np.ndarray:
    """Build standardized companion level + temporal innovation features ``(N, T, 2*K)``."""
    n_samples, n_steps, _ = X_masked_3d.shape
    n_comp = len(companion_indices)
    Z = np.zeros((n_samples, n_steps, 2 * n_comp), dtype=np.float64)

    for k, (c_idx, mu_c, sd_c) in enumerate(zip(companion_indices, companion_means, companion_stds, strict=True)):
        inv_sd = 1.0 / max(float(sd_c), 1e-6)
        raw_c = X_masked_3d[:, :, c_idx]
        obs_c = ~np.isnan(raw_c)
        filled_c = np.where(obs_c, raw_c, X_temp_3d[:, :, c_idx])
        smooth_c = X_smooth_3d[:, :, c_idx]

        Z[:, :, 2 * k] = (filled_c - float(mu_c)) * inv_sd
        Z[:, :, 2 * k + 1] = np.where(obs_c, (filled_c - smooth_c) * inv_sd, 0.0)

    return Z


def _fit_ridge_closed_form(Z_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, float, float]:
    """Fit centered Ridge regression via SVD and return ``(weights, intercept, eff_df)``."""
    z_mean = np.mean(Z_tr, axis=0)
    y_mean = float(np.mean(y_tr))
    Zc = Z_tr - z_mean
    yc = y_tr - y_mean

    _, s, vt = np.linalg.svd(Zc, full_matrices=False)
    s2 = s * s
    denom = s2 + float(alpha)
    eff_df = float(np.sum(s2 / denom))

    # w = (Zc^T Zc + alpha I)^-1 Zc^T yc
    rhs = Zc.T @ yc
    # vt is (r, p), w = vt.T @ ((vt @ rhs) / denom)
    w = vt.T @ ((vt @ rhs) / denom)
    intercept = y_mean - float(z_mean @ w)
    return w, intercept, eff_df


def _select_top_companions(
    X_3d: np.ndarray,
    target_idx: int,
    max_companions: int = 12,
) -> tuple[int, ...]:
    """Select top-K companion features ranked by absolute Pearson correlation with ``target_idx``."""
    n_features = X_3d.shape[2]
    y_flat = X_3d[:, :, target_idx].ravel()
    obs_y = ~np.isnan(y_flat)

    scored: list[tuple[float, int]] = []
    for c in range(n_features):
        if c == target_idx:
            continue
        x_flat = X_3d[:, :, c].ravel()
        joint = obs_y & (~np.isnan(x_flat))
        if int(np.sum(joint)) < 10:
            scored.append((0.0, c))
            continue
        yc = y_flat[joint] - float(np.mean(y_flat[joint]))
        xc = x_flat[joint] - float(np.mean(x_flat[joint]))
        denom = float(np.sqrt(np.sum(yc * yc) * np.sum(xc * xc)))
        corr = abs(float(np.sum(yc * xc)) / denom) if denom > 1e-12 else 0.0
        scored.append((corr, c))

    scored.sort(key=lambda item: item[0], reverse=True)
    return tuple(c for _, c in scored[:max_companions])


def fit_cross_feature_couplers(
    X_3d: np.ndarray,
    feature_results: list[FeatureFitResult],
    *,
    kernel_size: int | tuple[int, ...],
    boundary: str,
    likelihood: str,
    gap_fallback: str,
    cross_feature: str = "auto",
    max_fit_samples: int = 256,
    seed: int = 42,
    val_3d: np.ndarray | None = None,
    val_ori_3d: np.ndarray | None = None,
) -> list[CrossFeatureFitResult]:
    """Fit AIC-gated Ridge cross-feature residual couplers across all ``F`` features."""
    n_samples, n_steps, n_features = X_3d.shape
    if n_features <= 1 or cross_feature == "none":
        return [CrossFeatureFitResult() for _ in range(n_features)]

    rng = np.random.default_rng(seed + 919)

    if val_3d is not None and val_ori_3d is not None:
        X_true = val_ori_3d
        X_masked = val_3d
        eval_mask_3d = np.isnan(val_3d) & (~np.isnan(val_ori_3d))
        if X_true.shape[0] > max_fit_samples:
            pick = rng.choice(X_true.shape[0], size=max_fit_samples, replace=False)
            X_true = X_true[pick]
            X_masked = X_masked[pick]
            eval_mask_3d = eval_mask_3d[pick]
    else:
        if n_samples > max_fit_samples:
            pick = rng.choice(n_samples, size=max_fit_samples, replace=False)
            X_true = X_3d[pick]
        else:
            X_true = X_3d
        obs_3d = ~np.isnan(X_true)
        # Generate independent per-feature evaluation masks (mix of point + block)
        syn = rng.random(X_true.shape) < 0.08
        if n_steps >= 6:
            blk = min(max(2, n_steps // 14), 12)
            for i in range(X_true.shape[0]):
                for f in range(n_features):
                    if rng.random() < 0.6:
                        st = int(rng.integers(0, max(1, n_steps - blk + 1)))
                        syn[i, st : st + blk, f] = True
        eval_mask_3d = syn & obs_3d
        # Keep >= 1 observed entry per (sample, feature) where >= 2 exist
        for i in range(X_true.shape[0]):
            for f in range(n_features):
                o_idx = np.where(obs_3d[i, :, f])[0]
                if o_idx.size < 2:
                    eval_mask_3d[i, :, f] = False
                elif np.all(eval_mask_3d[i, o_idx, f]):
                    eval_mask_3d[i, o_idx[rng.integers(0, o_idx.size)], f] = False
        X_masked = X_true.copy()
        X_masked[eval_mask_3d] = np.nan

    n_sub = X_true.shape[0]
    X_temp = np.empty_like(X_true, dtype=np.float64)
    X_smooth = np.empty_like(X_true, dtype=np.float64)
    comp_means_all: list[float] = []
    comp_stds_all: list[float] = []

    for f_idx, res in enumerate(feature_results):
        obs_f = ~np.isnan(X_3d[:, :, f_idx])
        vals_f = X_3d[:, :, f_idx][obs_f]
        mu_f = float(np.mean(vals_f)) if vals_f.size > 0 else 0.0
        sd_f = max(float(np.std(vals_f)), 1e-6) if vals_f.size > 0 else 1.0
        comp_means_all.append(mu_f)
        comp_stds_all.append(sd_f)

        X_temp[:, :, f_idx] = masked_gaussian_convolve_batch(
            X_masked[:, :, f_idx],
            periods=res.selected_periods,
            stddevs=res.stddevs,
            kernel_size=kernel_size,
            boundary=boundary,
            preserve_observed=True,
            gap_fallback=gap_fallback,
            max_fallback_iters=2,
            fallback_fill_value=res.cohort_mean,
            detrend_period=res.detrend_period,
        )
        X_smooth[:, :, f_idx] = masked_gaussian_convolve_batch(
            X_masked[:, :, f_idx],
            periods=res.selected_periods,
            stddevs=res.stddevs,
            kernel_size=kernel_size,
            boundary=boundary,
            preserve_observed=False,
            gap_fallback=gap_fallback,
            max_fallback_iters=2,
            fallback_fill_value=res.cohort_mean,
            detrend_period=res.detrend_period,
        )

    # 2-fold entity split (or temporal split when n_sub == 1)
    if n_sub >= 2:
        fold_mask_a = np.zeros((n_sub, n_steps), dtype=bool)
        fold_mask_a[0::2, :] = True
    else:
        fold_mask_a = np.zeros((n_sub, n_steps), dtype=bool)
        fold_mask_a[:, : n_steps // 2] = True
    fold_mask_b = ~fold_mask_a

    results: list[CrossFeatureFitResult] = []
    for f_idx, res in enumerate(feature_results):
        ev_mask = eval_mask_3d[:, :, f_idx] & (~np.isnan(X_true[:, :, f_idx]))
        n_ev = int(np.sum(ev_mask))
        if n_ev < 20 or not np.any(ev_mask & fold_mask_a) or not np.any(ev_mask & fold_mask_b):
            results.append(CrossFeatureFitResult())
            continue

        companions = _select_top_companions(X_3d, f_idx, max_companions=12)
        if not companions:
            results.append(CrossFeatureFitResult())
            continue

        c_means = tuple(comp_means_all[c] for c in companions)
        c_stds = tuple(comp_stds_all[c] for c in companions)
        Z = build_companion_features(X_masked, X_temp, X_smooth, companions, c_means, c_stds)

        y_true_2d = X_true[:, :, f_idx]
        pred_temp_2d = X_temp[:, :, f_idx]
        resid_2d = y_true_2d - pred_temp_2d

        k_temp = 1 + len(res.selected_periods) + (1 if res.detrend_period is not None else 0)
        temp_aic = compute_aic(y_true_2d, pred_temp_2d, ev_mask, n_params=k_temp, likelihood=likelihood)
        temp_mse = float(np.mean(resid_2d[ev_mask] ** 2))

        mask_a = ev_mask & fold_mask_a
        mask_b = ev_mask & fold_mask_b
        Z_a, y_a = Z[mask_a], resid_2d[mask_a]
        Z_b, y_b = Z[mask_b], resid_2d[mask_b]

        best_alpha = _RIDGE_ALPHAS[-1]
        best_mv_aic = float("inf")
        best_mv_mse = float("inf")

        for alpha in _RIDGE_ALPHAS:
            w_ab, b_ab, df_ab = _fit_ridge_closed_form(Z_a, y_a, alpha)
            w_ba, b_ba, df_ba = _fit_ridge_closed_form(Z_b, y_b, alpha)

            pred_oof = pred_temp_2d.copy()
            pred_oof[mask_b] += Z_b @ w_ab + b_ab
            pred_oof[mask_a] += Z_a @ w_ba + b_ba

            eff_df = max(1, round(0.5 * (df_ab + df_ba)))
            mv_aic = compute_aic(y_true_2d, pred_oof, ev_mask, n_params=k_temp + eff_df, likelihood=likelihood)
            mv_mse = float(np.mean((y_true_2d[ev_mask] - pred_oof[ev_mask]) ** 2))

            if mv_aic < best_mv_aic:
                best_mv_aic = mv_aic
                best_mv_mse = mv_mse
                best_alpha = float(alpha)

        should_enable = cross_feature == "ridge" or (best_mv_aic < temp_aic - 1e-6 and best_mv_mse < 0.99 * temp_mse)
        if not should_enable:
            results.append(
                CrossFeatureFitResult(
                    enabled=False,
                    temporal_aic=float(temp_aic),
                    coupled_aic=float(best_mv_aic),
                )
            )
            continue

        w_full, b_full, _ = _fit_ridge_closed_form(Z[ev_mask], resid_2d[ev_mask], best_alpha)
        results.append(
            CrossFeatureFitResult(
                enabled=True,
                companion_indices=companions,
                companion_means=c_means,
                companion_stds=c_stds,
                weights=tuple(float(v) for v in w_full),
                intercept=float(b_full),
                alpha=best_alpha,
                temporal_aic=float(temp_aic),
                coupled_aic=float(best_mv_aic),
            )
        )

    return results


def apply_cross_feature_couplers(
    X_orig_3d: np.ndarray,
    X_temp_3d: np.ndarray,
    feature_results: list[FeatureFitResult],
    *,
    kernel_size: int | tuple[int, ...],
    boundary: str,
    gap_fallback: str,
) -> np.ndarray:
    """Refine missing entries in ``X_temp_3d`` using enabled cross-feature Ridge couplers."""
    enabled_indices = [idx for idx, r in enumerate(feature_results) if r.cross_feature.enabled]
    if not enabled_indices:
        return X_temp_3d

    needed_companions: set[int] = set()
    for idx in enabled_indices:
        needed_companions.update(feature_results[idx].cross_feature.companion_indices)

    X_smooth_3d = X_temp_3d.copy()
    for c_idx in sorted(needed_companions):
        res_c = feature_results[c_idx]
        X_smooth_3d[:, :, c_idx] = masked_gaussian_convolve_batch(
            X_orig_3d[:, :, c_idx],
            periods=res_c.selected_periods,
            stddevs=res_c.stddevs,
            kernel_size=kernel_size,
            boundary=boundary,
            preserve_observed=False,
            gap_fallback=gap_fallback,
            fallback_fill_value=res_c.cohort_mean,
            detrend_period=res_c.detrend_period,
        )

    out = X_temp_3d.copy()
    for f_idx in enabled_indices:
        cf = feature_results[f_idx].cross_feature
        miss_f = np.isnan(X_orig_3d[:, :, f_idx])
        if not np.any(miss_f):
            continue
        Z = build_companion_features(
            X_orig_3d,
            X_temp_3d,
            X_smooth_3d,
            cf.companion_indices,
            cf.companion_means,
            cf.companion_stds,
        )
        w = np.asarray(cf.weights, dtype=np.float64)
        delta = Z[miss_f] @ w + float(cf.intercept)
        delta = np.where(np.isfinite(delta), delta, 0.0)
        out[:, :, f_idx][miss_f] = X_temp_3d[:, :, f_idx][miss_f] + delta

    return out
