"""Generate a publication-grade hero figure illustrating PMSI periodic folding and kernel imputation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

from pmsi import PMSIImputer
from pmsi.kernel import make_1d_gaussian_kernel


def main() -> None:
    rng = np.random.default_rng(2026)
    n_weeks = 6
    hours_per_week = 168
    n_steps = n_weeks * hours_per_week
    t = np.arange(n_steps, dtype=np.float64)

    # Multi-scale physiological signal: circadian rhythm + weekday/weekend profile + sharp activity spikes
    hour_of_day = t % 24.0
    day_of_week = (t // 24.0) % 7.0
    circadian = 68.0 + 11.0 * np.sin(2.0 * np.pi * (hour_of_day - 7.0) / 24.0)
    morning_spike = 18.0 * np.exp(-0.5 * ((hour_of_day - 8.5) / 1.1) ** 2) * (day_of_week >= 1) * (day_of_week <= 5)
    evening_peak = 12.0 * np.exp(-0.5 * ((hour_of_day - 18.0) / 1.4) ** 2)
    weekend_shift = 6.0 * np.exp(-0.5 * ((hour_of_day - 13.0) / 2.2) ** 2) * ((day_of_week == 0) | (day_of_week == 6))
    noise = rng.normal(0.0, 1.8, size=n_steps)
    clean_1d = circadian + morning_spike + evening_peak + weekend_shift + noise

    # Inject structured missing blocks (matching the visual layout of weekly wearable data)
    miss_1d = clean_1d.copy()
    miss_2d_view = miss_1d.reshape(n_weeks, hours_per_week)
    # Prominent Monday missing block in week 2 (2021-07-26)
    miss_2d_view[1, 24:44] = np.nan
    # Additional realistic gaps
    miss_2d_view[1, 0:4] = np.nan
    miss_2d_view[3, 8:14] = np.nan
    miss_2d_view[4, 162:168] = np.nan

    # Fit real PMSIImputer on 1D periodic series (folded along 24h & 168h)
    imputer = PMSIImputer(
        candidate_periods=(24.0, 168.0),
        detrend_mode="none",
        kernel_size=7,
        max_evals=40,
        seed=42,
    )
    imputed_1d = imputer.fit_transform(miss_1d)
    res = imputer.feature_results_[0]
    print(f"Hero fit -> selected_periods={res.selected_periods}, stddevs={[round(s, 3) for s in res.stddevs]}")

    in_mat = miss_1d.reshape(n_weeks, hours_per_week)
    out_mat = imputed_1d.reshape(n_weeks, hours_per_week)

    # Extract actual learned 2D kernel slice (5x5 central neighborhood across outer & base axes)
    stddevs = res.stddevs
    sigma_base = stddevs[0]
    sigma_outer = stddevs[1] if len(stddevs) > 1 else 0.8
    k_y = make_1d_gaussian_kernel(5, sigma_outer)
    k_x = make_1d_gaussian_kernel(5, sigma_base)
    kernel_2d = np.outer(k_y, k_x)
    kernel_2d /= np.sum(kernel_2d)

    # Plotting
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )
    fig = plt.figure(figsize=(14.5, 5.2), dpi=300, facecolor="white")

    ax_left = fig.add_axes([0.07, 0.14, 0.335, 0.71])
    ax_right = fig.add_axes([0.595, 0.14, 0.335, 0.71])
    ax_kernel = fig.add_axes([0.43, 0.34, 0.135, 0.35], zorder=10)

    cmap_main = plt.get_cmap("viridis").copy()
    cmap_main.set_bad(color="white")
    vmin, vmax = float(np.nanpercentile(clean_1d, 2)), float(np.nanpercentile(clean_1d, 99))

    week_labels = ["2021-07-19", "2021-07-26", "2021-08-02", "2021-08-09", "2021-08-16", "2021-08-23"]
    day_labels = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    day_centers = [d * 24 + 12 for d in range(7)]

    for ax, mat, title in (
        (ax_left, in_mat, "Input: Partially-Observed Periodic Tensor"),
        (ax_right, out_mat, "Output: PMSI Reconstructed Tensor"),
    ):
        ax.imshow(mat, aspect="auto", cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="nearest")
        for d in range(1, 7):
            ax.axvline(d * 24 - 0.5, color="white", alpha=0.22, linewidth=0.7)
        for w in range(1, n_weeks):
            ax.axhline(w - 0.5, color="white", alpha=0.22, linewidth=0.7)
        ax.set_xticks(day_centers)
        ax.set_xticklabels(day_labels, fontsize=8.5, color="#334155")
        ax.set_yticks(range(n_weeks))
        ax.set_yticklabels(week_labels, fontsize=8.5, color="#334155")
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a", pad=10)

    ax_right.set_yticklabels([])

    # Highlight imputed Monday block on both panels
    gap_rect_left = Rectangle((23.5, 0.5), 20.0, 1.0, fill=False, edgecolor="#ef4444", linewidth=1.6, linestyle="--")
    ax_left.add_patch(gap_rect_left)
    gap_rect_right = Rectangle((23.5, 0.5), 20.0, 1.0, fill=False, edgecolor="#ef4444", linewidth=1.6, linestyle="--")
    ax_right.add_patch(gap_rect_right)

    # Render learned Gaussian kernel inset
    ax_kernel.imshow(kernel_2d, cmap="magma", aspect="equal", interpolation="nearest")
    ax_kernel.set_xticks([])
    ax_kernel.set_yticks([])
    for spine in ax_kernel.spines.values():
        spine.set_edgecolor("#0f172a")
        spine.set_linewidth(1.5)
    for r in range(kernel_2d.shape[0]):
        for c in range(kernel_2d.shape[1]):
            val = kernel_2d[r, c]
            txt_color = "#0f172a" if val > 0.55 * np.max(kernel_2d) else "#f8fafc"
            ax_kernel.text(
                c, r, f"{val:.2f}", ha="center", va="center", fontsize=6.5, fontweight="bold", color=txt_color
            )
    ax_kernel.set_title("Learned Periodic Kernel", fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)
    ax_kernel.set_xlabel("Hour offset", fontsize=7.5, color="#475569", labelpad=3)
    ax_kernel.set_ylabel("Week offset", fontsize=7.5, color="#475569", labelpad=3)

    # Dashed red projection lines from left missing block to kernel inset
    for y_box, y_ax in ((0.5, 1.0), (1.5, 0.0)):
        conn = ConnectionPatch(
            xyA=(43.5, y_box),
            coordsA=ax_left.transData,
            xyB=(0.0, y_ax),
            coordsB=ax_kernel.transAxes,
            color="#ef4444",
            linewidth=1.1,
            linestyle="--",
            zorder=9,
        )
        fig.add_artist(conn)

    # Solid red arrow from right edge of kernel inset to reconstructed region on right panel
    arrow = ConnectionPatch(
        xyA=(1.02, 0.5),
        coordsA=ax_kernel.transAxes,
        xyB=(33.5, 1.0),
        coordsB=ax_right.transData,
        color="#ef4444",
        linewidth=2.0,
        arrowstyle="-|>,head_length=0.6,head_width=0.35",
        zorder=11,
    )
    fig.add_artist(arrow)

    fig.suptitle(
        "Periodic Multi-Scale Imputation (PMSI): Tensor Folding & Masked Gaussian Kernel Reconstruction",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )

    out_path = Path(__file__).resolve().parents[1] / "assets" / "pmsi_hero.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved hero figure to {out_path}")


if __name__ == "__main__":
    main()
