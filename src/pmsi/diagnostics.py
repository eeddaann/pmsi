"""Interpretability and diagnostic reporting helpers for fitted PMSI models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .imputer import PMSIImputer


def summarize_fit(imputer: PMSIImputer) -> str:
    """Return a human-readable summary of discovered periodicities, AIC scores, and bandwidths."""
    if not imputer.is_fitted_:
        return "PMSIImputer (not fitted)"

    lines = [
        f"PMSIImputer (features={imputer.n_features_}, n_steps={imputer.n_steps_}, "
        f"likelihood={imputer.likelihood}, boundary={imputer.boundary})"
    ]
    for res in imputer.feature_results_:
        miss_p = res.missingness.selected_periods
        miss_s = [round(s, 3) for s in res.missingness.stddevs]
        obs_s = [round(s, 3) for s in res.stddevs]
        lines.append(
            f"  Feature {res.feature_index}: "
            f"obs_periods={res.selected_periods} stddevs={obs_s} | "
            f"miss_periods={miss_p} miss_stddevs={miss_s} (rate={res.missingness.empirical_missing_rate:.3f})"
        )
        for ev in res.aic_table:
            lines.append(
                f"    dim={1 + len(ev.periods)}D periods={ev.periods} -> "
                f"AIC={ev.aic:.2f}, stddevs={[round(s, 3) for s in ev.stddevs]}"
            )
    return "\n".join(lines)


def fit_report_dict(imputer: PMSIImputer) -> dict[str, Any]:
    """Return structured diagnostic metadata from a fitted :class:`PMSIImputer`."""
    return imputer.to_state_dict()
