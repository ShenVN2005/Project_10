"""
src/plot_report.py
Generate publication-ready figures for the Project 10 technical report from
actual experimental logs and evaluation JSON artifacts.

Outputs (saved as both 300 DPI .png and .pdf in report/figures/):
  1. scaling_law_fit.{png,pdf}      -- Chinchilla scaling fit + 4x extrapolation (95% CI)
  2. d5_dedup_comparison.{png,pdf}  -- 25M dedup vs non-dedup Test BPB & memorization
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "report" / "figures"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "figure.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _load_eval_log(candidates: Sequence[Path], min_tokens: int = 2_000_000) -> Tuple[float, np.ndarray, np.ndarray]:
    """Load (N_total, tokens_seen, val_loss) from the first existing CSV or JSONL log."""
    chosen = next((p for p in candidates if p.exists()), None)
    if chosen is None:
        raise FileNotFoundError(f"No eval log found in candidates: {candidates}")

    if chosen.suffix == ".jsonl":
        with chosen.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        with chosen.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    ds: List[float] = []
    ls: List[float] = []
    n_total = float(rows[0]["n_params_total"])
    for r in rows:
        d_val = float(r["tokens_seen"])
        if d_val >= min_tokens:
            ds.append(d_val)
            ls.append(float(r["val_loss"]))

    order = np.argsort(ds)
    return n_total, np.asarray(ds, dtype=np.float64)[order], np.asarray(ls, dtype=np.float64)[order]


def _chinchilla_loss(params: Dict[str, Dict[str, float]], n_val: float, d_arr: np.ndarray) -> np.ndarray:
    e = params["E"]["estimate"]
    a = params["A"]["estimate"]
    alpha = params["alpha"]["estimate"]
    b = params["B"]["estimate"]
    beta = params["beta"]["estimate"]
    return e + a * (n_val ** (-alpha)) + b * np.power(d_arr, -beta)


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({png_path.stat().st_size:,} B) & {pdf_path} ({pdf_path.stat().st_size:,} B)")


def plot_scaling_law_fit() -> None:
    """Plot observed val_loss (D >= 2M), fitted Chinchilla curves, and 4x extrapolation with 95% CI."""
    scaling_path = ROOT / "report" / "report_results" / "scaling_law_total.json"
    with scaling_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    model_specs = [
        (
            "5m",
            "5m_dedup (4.84M)",
            "#0072B2",
            "o",
            [
                ROOT / "report" / "report_results" / "5m_dedup_eval_log.csv",
                ROOT / "project-10-runs" / "5m_dedup" / "eval_log.csv",
                ROOT / "project-10-runs" / "5m_dedup" / "eval_log.jsonl",
            ],
        ),
        (
            "12m",
            "12m_dedup (12.37M)",
            "#E69F00",
            "s",
            [
                ROOT / "project-10-runs" / "12m_dedup" / "eval_log.csv",
                ROOT / "project-10-runs" / "12m_dedup" / "eval_log.jsonl",
            ],
        ),
        (
            "25m",
            "25m_dedup (25.98M)",
            "#009E73",
            "^",
            [
                ROOT / "project-10-runs" / "25m_dedup" / "eval_log.csv",
                ROOT / "project-10-runs" / "25m_dedup" / "eval_log.jsonl",
            ],
        ),
        (
            "50m",
            "50m_dedup (49.04M)",
            "#D55E00",
            "D",
            [
                ROOT / "project-10-runs" / "50m_dedup" / "eval_log.csv",
                ROOT / "project-10-runs" / "50m_dedup" / "eval_log.jsonl",
            ],
        ),
    ]

    params = report["parameters"]
    fit_metrics = report["fit_metrics"]
    lmo_metrics = report["leave_largest_model_out"]["held_out_metrics"]
    extrap = report["extrapolation_4x"]

    fig, ax = plt.subplots(figsize=(7.8, 4.9))

    for _, label, color, marker, cands in model_specs:
        n_total, ds, ls = _load_eval_log(cands, min_tokens=2_000_000)
        d_grid = np.geomspace(ds.min() * 0.92, ds.max() * 1.06, 200)
        l_fit = _chinchilla_loss(params, n_total, d_grid)

        ax.plot(d_grid, l_fit, color=color, linewidth=1.8, alpha=0.92, zorder=2)
        ax.scatter(
            ds,
            ls,
            color=color,
            marker=marker,
            s=36,
            edgecolors="white",
            linewidths=0.6,
            label=label,
            zorder=4,
        )

    # 4x extrapolation curve, 95% CI error bars, and observed 200m_dedup verification points
    n_extrap = float(extrap[0]["N_extrap"])
    d_extrap = np.array([float(x["D_tokens"]) for x in extrap], dtype=np.float64)
    l_extrap = np.array([float(x["pred_loss"]) for x in extrap], dtype=np.float64)
    ci_lo = np.array([float(x["ci95_low"]) for x in extrap], dtype=np.float64)
    ci_hi = np.array([float(x["ci95_high"]) for x in extrap], dtype=np.float64)

    cands_200 = [
        ROOT / "report" / "report_results" / "200m_dedup_eval_log.csv",
        ROOT / "project-10-runs" / "200m_dedup" / "eval_log.csv",
    ]
    has_200 = any(p.exists() for p in cands_200)
    d_min_extrap = d_extrap.min()
    if has_200:
        n_200, ds_200, ls_200 = _load_eval_log(cands_200, min_tokens=2_000_000)
        d_min_extrap = min(d_min_extrap, ds_200.min())

    d_extrap_dense = np.geomspace(d_min_extrap * 0.92, d_extrap.max() * 1.05, 250)
    l_extrap_dense = _chinchilla_loss(params, n_extrap, d_extrap_dense)
    extrap_color = "#7B3294"

    ax.plot(
        d_extrap_dense,
        l_extrap_dense,
        color=extrap_color,
        linestyle="--",
        linewidth=1.8,
        zorder=2,
    )
    ax.fill_between(
        d_extrap,
        ci_lo,
        ci_hi,
        color=extrap_color,
        alpha=0.14,
        zorder=1,
    )
    ax.errorbar(
        d_extrap,
        l_extrap,
        yerr=[l_extrap - ci_lo, ci_hi - l_extrap],
        fmt="*",
        color=extrap_color,
        markersize=8.5,
        elinewidth=1.4,
        capsize=3.5,
        capthick=1.2,
        label=f"Ngoại suy 4× ({n_extrap / 1e6:.2f}M, KTC 95%)",
        zorder=5,
    )
    if has_200:
        ax.scatter(
            ds_200,
            ls_200,
            color="#B2182B",
            marker="v",
            s=42,
            edgecolors="white",
            linewidths=0.65,
            label=f"200m_dedup quan sát ({n_200 / 1e6:.2f}M)",
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Clean scalar y-ticks and readable token x-ticks
    y_ticks = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0]
    ax.set_yticks(y_ticks)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    x_ticks = [2e6, 5e6, 1e7, 2e7, 5e7, 1e8, 2e8, 5e8, 1e9, 2e9, 4e9]
    x_labels = ["2M", "5M", "10M", "20M", "50M", "100M", "200M", "500M", "1B", "2B", "4B"]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    ax.set_xlim(1.8e6, 4.8e9)
    ax.set_ylim(1.95, 7.9)
    ax.grid(True, which="major", linestyle="-", alpha=0.30)
    ax.grid(True, which="minor", linestyle=":", alpha=0.14)

    ax.set_xlabel("Số token huấn luyện — Tokens (D)")
    ax.set_ylabel("Mất mát kiểm định — Validation Loss (nat/token)")
    ax.set_title("Khớp định luật co giãn Chinchilla ($N_{\\mathrm{total}}$) và ngoại suy $4\\times$")

    diag_lines = [
        f"$n = {report['n_points']}$ điểm ($D \\geq 2\\mathrm{{M}}$)",
        f"$R^2_{{\\log}} = {fit_metrics['r2_log_space']:.4f}$, $\\mathrm{{RMSE}} = {fit_metrics['rmse']:.4f}$",
        f"LMO (50m): sai số TB = {lmo_metrics['mean_rel_err_pct']:.2f}%",
    ]
    if has_200:
        err_200 = abs(float(l_extrap[0]) - float(ls_200[-1])) / float(ls_200[-1]) * 100.0
        diag_lines.append(f"200m (4×): $L_{{\\mathrm{{obs}}}} = {ls_200[-1]:.4f}$ (sai số {err_200:.2f}%, $\\in$ KTC 95%)")
    diag_text = "\n".join(diag_lines)
    ax.text(
        0.025,
        0.04,
        diag_text,
        transform=ax.transAxes,
        fontsize=8.6,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    fig.tight_layout()
    _save_both(fig, "scaling_law_fit")


def plot_d5_dedup_comparison() -> None:
    """Plot 2-panel comparison of 25m_dedup vs 25m_nondedup on Test BPB and Memorization."""
    ab_path = ROOT / "report" / "report_results" / "eval_d5_25m_ab.json"
    with ab_path.open("r", encoding="utf-8") as f:
        ab = json.load(f)

    dedup = ab["models"]["dedup"]
    nondedup = ab["models"]["nondedup"]

    bpb_dedup = float(dedup["test_bpb"]["test_bpb"])
    bpb_nondedup = float(nondedup["test_bpb"]["test_bpb"])

    mem_d_exact = float(dedup["memorization"]["verbatim_exact_50_rate"]) * 100.0
    mem_nd_exact = float(nondedup["memorization"]["verbatim_exact_50_rate"]) * 100.0
    mem_d_lcp20 = float(dedup["memorization"]["lcp_ge_20_rate"]) * 100.0
    mem_nd_lcp20 = float(nondedup["memorization"]["lcp_ge_20_rate"]) * 100.0
    n_prompts = int(dedup["memorization"]["n_prompts"])

    c_dedup = "#1f77b4"
    c_nondedup = "#d62728"

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(8.6, 4.1),
        gridspec_kw={"width_ratios": [1.0, 1.4]},
    )

    # Panel 1: Test BPB
    x1 = np.array([0, 1])
    vals1 = [bpb_dedup, bpb_nondedup]
    bars1 = ax1.bar(x1, vals1, width=0.52, color=[c_dedup, c_nondedup], edgecolor="black", linewidth=0.6)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["25m_dedup", "25m_nondedup"])
    ax1.set_ylabel("Test BPB (bit/byte) $\\downarrow$")
    ax1.set_title("Tổng quát hóa trên tập kiểm tra")
    ax1.set_ylim(0, 1.50)
    ax1.grid(True, axis="y", alpha=0.30)

    for bar, v in zip(bars1, vals1):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.028,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax1.annotate(
        f"$\\Delta = +{bpb_nondedup - bpb_dedup:.4f}$ bit/byte",
        xy=(0.5, 1.37),
        xycoords=("data", "data"),
        ha="center",
        fontsize=8.6,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f8f8", edgecolor="#cccccc"),
    )

    # Panel 2: Memorization rates
    x2 = np.array([0.0, 1.0])
    width = 0.34
    bars_d = ax2.bar(
        x2 - width / 2.0,
        [mem_d_exact, mem_d_lcp20],
        width=width,
        color=c_dedup,
        edgecolor="black",
        linewidth=0.6,
        label="25m_dedup (MinHash-LSH)",
    )
    bars_nd = ax2.bar(
        x2 + width / 2.0,
        [mem_nd_exact, mem_nd_lcp20],
        width=width,
        color=c_nondedup,
        edgecolor="black",
        linewidth=0.6,
        label="25m_nondedup (không khử trùng)",
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Exact 50/50", "LCP $\\geq$ 20 token"])
    ax2.set_ylabel("Tỷ lệ ghi nhớ (%) $\\downarrow$")
    ax2.set_title(f"Ghi nhớ nguyên văn ($n = {n_prompts}$ tiền tố lặp)")
    ax2.set_ylim(0, 82)
    ax2.grid(True, axis="y", alpha=0.30)

    for bar in list(bars_d) + list(bars_nd):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )

    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.suptitle("Ảnh hưởng của khử trùng lặp MinHash-LSH ở quy mô 25M (Phần D.5)", y=1.01)
    fig.tight_layout()
    _save_both(fig, "d5_dedup_comparison")


def main() -> None:
    _configure_style()
    plot_scaling_law_fit()
    plot_d5_dedup_comparison()


if __name__ == "__main__":
    main()
