"""
src/scaling_law.py
Part A.4 & C.5: Chinchilla Scaling Law fitting in log-space with Huber loss,
stratified bootstrap 95% confidence intervals, 4x model extrapolation,
leave-largest-model-out validation, and analytical IsoFLOP optimal (N*(C), D*(C)).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp


def predict_log_loss(theta: np.ndarray, log_N: np.ndarray, log_D: np.ndarray) -> np.ndarray:
    """
    theta = [log_E, log_A, alpha, log_B, beta]
    log L_hat(N, D) = log(exp(log_E) + exp(log_A - alpha*log_N) + exp(log_B - beta*log_D))
    """
    log_E, log_A, alpha, log_B, beta = theta
    term_E = np.full_like(log_N, log_E, dtype=np.float64)
    term_N = log_A - alpha * log_N
    term_D = log_B - beta * log_D
    return logsumexp(np.vstack([term_E, term_N, term_D]), axis=0)


def predict_loss(params: Dict[str, float], N: np.ndarray, D: np.ndarray) -> np.ndarray:
    return (
        params["E"]
        + params["A"] * np.power(N, -params["alpha"])
        + params["B"] * np.power(D, -params["beta"])
    )


def theta_to_params(theta: np.ndarray) -> Dict[str, float]:
    return {
        "E": float(np.exp(theta[0])),
        "A": float(np.exp(theta[1])),
        "alpha": float(theta[2]),
        "B": float(np.exp(theta[3])),
        "beta": float(theta[4]),
    }


def fit_scaling_law_multistart(
    N: np.ndarray,
    D: np.ndarray,
    L: np.ndarray,
    huber_delta: float = 1e-3,
    n_starts: int = 40,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Multi-start nonlinear least squares in log-space with Huber loss.
    Returns best theta = [log_E, log_A, alpha, log_B, beta] and best cost.
    """
    log_N = np.log(N.astype(np.float64))
    log_D = np.log(D.astype(np.float64))
    log_L = np.log(L.astype(np.float64))

    def residuals(theta: np.ndarray) -> np.ndarray:
        return predict_log_loss(theta, log_N, log_D) - log_L

    # Reasonable physical bounds: E in [e^-3, min(L)], alpha, beta in [0.02, 2.0]
    min_log_L = float(np.min(log_L))
    lower = np.array([-3.0, -5.0, 0.02, -5.0, 0.02], dtype=np.float64)
    upper = np.array([min_log_L + 0.05, 30.0, 2.0, 30.0, 2.0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    # Include Chinchilla-like prior start + randomized multi-starts
    init_list = [
        np.array([np.clip(min_log_L - 0.3, lower[0], upper[0]), 6.0, 0.34, 6.0, 0.28]),
        np.array([np.clip(min_log_L - 0.5, lower[0], upper[0]), 8.0, 0.40, 8.0, 0.35]),
    ]
    for _ in range(max(0, n_starts - len(init_list))):
        x0 = np.array(
            [
                rng.uniform(max(lower[0], min_log_L - 1.5), min(upper[0], min_log_L - 0.05)),
                rng.uniform(0.0, 15.0),
                rng.uniform(0.10, 0.80),
                rng.uniform(0.0, 15.0),
                rng.uniform(0.10, 0.80),
            ],
            dtype=np.float64,
        )
        init_list.append(x0)

    best_res = None
    for x0 in init_list:
        res = least_squares(
            residuals,
            x0=x0,
            bounds=(lower, upper),
            method="trf",
            loss="huber",
            f_scale=huber_delta,
            max_nfev=3000,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    return best_res.x, float(best_res.cost)


def fit_single_from_warmstart(
    N: np.ndarray,
    D: np.ndarray,
    L: np.ndarray,
    theta_init: np.ndarray,
    huber_delta: float = 1e-3,
) -> np.ndarray:
    """Fast warm-started fit used inside bootstrap iterations."""
    log_N = np.log(N.astype(np.float64))
    log_D = np.log(D.astype(np.float64))
    log_L = np.log(L.astype(np.float64))

    def residuals(theta: np.ndarray) -> np.ndarray:
        return predict_log_loss(theta, log_N, log_D) - log_L

    min_log_L = float(np.min(log_L))
    lower = np.array([-3.0, -5.0, 0.02, -5.0, 0.02], dtype=np.float64)
    upper = np.array([min_log_L + 0.05, 30.0, 2.0, 30.0, 2.0], dtype=np.float64)
    x0 = np.clip(theta_init, lower + 1e-6, upper - 1e-6)

    res = least_squares(
        residuals,
        x0=x0,
        bounds=(lower, upper),
        method="trf",
        loss="huber",
        f_scale=huber_delta,
        max_nfev=2000,
    )
    return res.x


def bootstrap_scaling_law(
    N: np.ndarray,
    D: np.ndarray,
    L: np.ndarray,
    theta_hat: np.ndarray,
    n_bootstrap: int = 500,
    huber_delta: float = 1e-3,
    stratified: bool = True,
    seed: int = 123,
) -> np.ndarray:
    """
    Bootstrap parameter distribution (n_bootstrap, 5) in theta-space.
    Stratifying by unique N guarantees every model scale appears in every resample.
    """
    rng = np.random.default_rng(seed)
    unique_N = np.unique(N)
    groups = [np.where(N == u)[0] for u in unique_N]
    n_total = len(N)

    thetas = np.empty((n_bootstrap, 5), dtype=np.float64)
    for b in range(n_bootstrap):
        if stratified and len(unique_N) > 1:
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        else:
            idx = rng.choice(n_total, size=n_total, replace=True)
        thetas[b] = fit_single_from_warmstart(
            N[idx], D[idx], L[idx], theta_init=theta_hat, huber_delta=huber_delta
        )
    return thetas


def compute_isoflop_optimal(params: Dict[str, float], C: float) -> Dict[str, float]:
    """
    Analytical Chinchilla IsoFLOP solution under C = 6 * N * D:
        G = (alpha * A / (beta * B))^(1 / (alpha + beta))
        a = beta / (alpha + beta),  b = alpha / (alpha + beta)
        N*(C) = G * (C / 6)^a,      D*(C) = G^(-1) * (C / 6)^b
    """
    alpha, beta = params["alpha"], params["beta"]
    A, B = params["A"], params["B"]
    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    c_over_6 = C / 6.0
    N_opt = G * (c_over_6 ** a)
    D_opt = (1.0 / G) * (c_over_6 ** b)
    L_opt = float(predict_loss(params, np.array([N_opt]), np.array([D_opt]))[0])
    return {
        "C_flops": float(C),
        "N_opt": float(N_opt),
        "D_opt": float(D_opt),
        "D_over_N_opt": float(D_opt / N_opt),
        "L_opt": L_opt,
        "a_exp": float(a),
        "b_exp": float(b),
    }


def summarize_ci(samples: np.ndarray, ci: float = 0.95) -> Tuple[float, float]:
    lo_q = (1.0 - ci) / 2.0 * 100.0
    hi_q = (1.0 + ci) / 2.0 * 100.0
    return float(np.percentile(samples, lo_q)), float(np.percentile(samples, hi_q))


def evaluate_fit_metrics(
    params: Dict[str, float], N: np.ndarray, D: np.ndarray, L: np.ndarray
) -> Dict[str, float]:
    L_hat = predict_loss(params, N, D)
    err = L_hat - L
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    rel_err = np.abs(err) / L
    ss_res = float(np.sum((np.log(L) - np.log(L_hat)) ** 2))
    ss_tot = float(np.sum((np.log(L) - np.mean(np.log(L))) ** 2))
    r2_log = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "rmse": rmse,
        "mae": mae,
        "mean_rel_err_pct": float(np.mean(rel_err) * 100.0),
        "max_rel_err_pct": float(np.max(rel_err) * 100.0),
        "r2_log_space": float(r2_log),
    }


def load_eval_logs(
    paths: List[str],
    n_col: str = "n_params_total",
    d_col: str = "tokens_seen",
    l_col: str = "val_loss",
    min_tokens: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Ns, Ds, Ls = [], [], []
    expanded: List[str] = []
    for p in paths:
        matches = glob.glob(p)
        expanded.extend(matches if matches else [p])

    for path in sorted(set(expanded)):
        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        else:
            with open(path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        for r in rows:
            d_val = float(r[d_col])
            if d_val < min_tokens:
                continue
            Ns.append(float(r[n_col]))
            Ds.append(d_val)
            Ls.append(float(r[l_col]))

    if len(Ns) < 6:
        raise ValueError(f"Need at least 6 data points to fit 5 parameters; got {len(Ns)}.")
    return np.array(Ns, dtype=np.float64), np.array(Ds, dtype=np.float64), np.array(Ls, dtype=np.float64)


def run_synthetic_sanity_check() -> None:
    """Verify optimizer and bootstrap CI recover known ground-truth parameters."""
    print("=== Running A.4 Synthetic Sanity Check ===")
    true_params = {"E": 1.75, "A": 350.0, "alpha": 0.34, "B": 420.0, "beta": 0.29}
    rng = np.random.default_rng(0)

    N_grid = np.array([4.84e6, 12.37e6, 25.98e6, 49.04e6])
    D_grid = np.geomspace(5e6, 5e8, num=10)
    Ns, Ds = np.meshgrid(N_grid, D_grid, indexing="ij")
    Ns, Ds = Ns.ravel(), Ds.ravel()
    L_clean = predict_loss(true_params, Ns, Ds)
    L_noisy = L_clean * np.exp(rng.normal(0.0, 0.002, size=len(L_clean)))

    theta_hat, _ = fit_scaling_law_multistart(Ns, Ds, L_noisy, huber_delta=1e-3, n_starts=30, seed=42)
    est = theta_to_params(theta_hat)
    boot_thetas = bootstrap_scaling_law(Ns, Ds, L_noisy, theta_hat, n_bootstrap=200, seed=42)

    for k, idx in [("E", 0), ("A", 1), ("alpha", 2), ("B", 3), ("beta", 4)]:
        samples = np.exp(boot_thetas[:, idx]) if k in {"E", "A", "B"} else boot_thetas[:, idx]
        lo, hi = summarize_ci(samples)
        rel_err = abs(est[k] - true_params[k]) / true_params[k] * 100.0
        print(f"  {k:<5}: true={true_params[k]:>8.4f} | est={est[k]:>8.4f} | 95% CI=[{lo:.4f}, {hi:.4f}] | rel_err={rel_err:.2f}%")
    assert abs(est["alpha"] - true_params["alpha"]) / true_params["alpha"] < 0.10
    assert abs(est["beta"] - true_params["beta"]) / true_params["beta"] < 0.10
    assert abs(est["E"] - true_params["E"]) / true_params["E"] < 0.05
    print("[PASS] Synthetic scaling law recovery check passed.\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit Chinchilla Scaling Law (A.4 & C.5)")
    p.add_argument("--logs", nargs="*", default=[], help="CSV/JSONL eval log paths or glob patterns")
    p.add_argument("--n_col", type=str, default="n_params_total", choices=["n_params_total", "n_params_non_emb"])
    p.add_argument("--d_col", type=str, default="tokens_seen")
    p.add_argument("--l_col", type=str, default="val_loss", choices=["val_loss", "val_bpb"])
    p.add_argument("--min_tokens", type=int, default=2_000_000, help="Drop early warmup transients below this D")
    p.add_argument("--huber_delta", type=float, default=1e-3)
    p.add_argument("--n_starts", type=int, default=50)
    p.add_argument("--n_bootstrap", type=int, default=500)
    p.add_argument("--extrap_scale", type=float, default=4.0, help="Extrapolate to extrap_scale * max(N)")
    p.add_argument("--out_json", type=str, default=None, help="Optional output JSON report path")
    p.add_argument("--sanity_check", action="store_true", help="Run synthetic parameter recovery sanity check")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.sanity_check or not args.logs:
        run_synthetic_sanity_check()
        if not args.logs:
            return

    N, D, L = load_eval_logs(
        args.logs,
        n_col=args.n_col,
        d_col=args.d_col,
        l_col=args.l_col,
        min_tokens=args.min_tokens,
    )
    print(f"Loaded {len(N)} points across {len(np.unique(N))} model sizes (N_col={args.n_col}, L_col={args.l_col}).")

    theta_hat, best_cost = fit_scaling_law_multistart(
        N, D, L, huber_delta=args.huber_delta, n_starts=args.n_starts
    )
    params = theta_to_params(theta_hat)
    fit_metrics = evaluate_fit_metrics(params, N, D, L)
    boot_thetas = bootstrap_scaling_law(
        N, D, L, theta_hat, n_bootstrap=args.n_bootstrap, huber_delta=args.huber_delta, stratified=True
    )

    # Parameter table with 95% bootstrap CIs
    param_report = {}
    print("\n=== Fitted Chinchilla Scaling Law Parameters (95% Stratified Bootstrap CI) ===")
    for k, idx in [("E", 0), ("A", 1), ("alpha", 2), ("B", 3), ("beta", 4)]:
        samples = np.exp(boot_thetas[:, idx]) if k in {"E", "A", "B"} else boot_thetas[:, idx]
        lo, hi = summarize_ci(samples)
        param_report[k] = {"estimate": params[k], "ci95_low": lo, "ci95_high": hi}
        print(f"  {k:<5} = {params[k]:>10.4f}  (95% CI: [{lo:.4f}, {hi:.4f}])")
    print(f"Fit diagnostics: {json.dumps(fit_metrics, indent=2)}")

    # C.5 Leave-largest-model-out extrapolation validation
    unique_N = np.sort(np.unique(N))
    lmo_report = None
    if len(unique_N) >= 4:
        largest_N = unique_N[-1]
        tr_mask = N < largest_N
        te_mask = N == largest_N
        theta_lmo, _ = fit_scaling_law_multistart(
            N[tr_mask], D[tr_mask], L[tr_mask], huber_delta=args.huber_delta, n_starts=args.n_starts
        )
        params_lmo = theta_to_params(theta_lmo)
        lmo_report = {
            "held_out_N": float(largest_N),
            "n_train_points": int(np.sum(tr_mask)),
            "n_test_points": int(np.sum(te_mask)),
            "lmo_params": params_lmo,
            "held_out_metrics": evaluate_fit_metrics(params_lmo, N[te_mask], D[te_mask], L[te_mask]),
        }
        print(
            f"\n=== C.5 Leave-Largest-Model-Out Validation (held-out N={largest_N:,.0f}) ===\n"
            f"  RMSE={lmo_report['held_out_metrics']['rmse']:.4f}, "
            f"Mean Rel Err={lmo_report['held_out_metrics']['mean_rel_err_pct']:.2f}%"
        )

    # C.5 Extrapolation to 4x larger model
    N_max = float(np.max(N))
    N_extrap = args.extrap_scale * N_max
    D_max = float(np.max(D))
    D_extrap_grid = [D_max, 2.0 * D_max, 4.0 * D_max, 20.0 * N_extrap]
    extrap_report = []
    print(f"\n=== C.5 Extrapolation to {args.extrap_scale:.1f}x Largest Model (N = {N_extrap:,.0f}) ===")
    for d_val in D_extrap_grid:
        l_pt = float(predict_loss(params, np.array([N_extrap]), np.array([d_val]))[0])
        l_boot = np.array(
            [
                predict_loss(theta_to_params(th), np.array([N_extrap]), np.array([d_val]))[0]
                for th in boot_thetas
            ]
        )
        lo, hi = summarize_ci(l_boot)
        entry = {
            "N_extrap": N_extrap,
            "D_tokens": float(d_val),
            "flops_6ND": float(6.0 * N_extrap * d_val),
            "pred_loss": l_pt,
            "ci95_low": lo,
            "ci95_high": hi,
        }
        extrap_report.append(entry)
        print(f"  D={d_val:>13,.0f} | pred_L={l_pt:.4f} (95% CI: [{lo:.4f}, {hi:.4f}])")

    # IsoFLOP optimal allocation (N*(C), D*(C)) with 95% CI
    C_obs_max = float(np.max(6.0 * N * D))
    C_grid = [C_obs_max * mult for mult in [0.25, 1.0, 4.0, 16.0, 64.0]]
    isoflop_report = []
    print("\n=== IsoFLOP Optimal Compute Allocation (N*(C), D*(C)) ===")
    for C in C_grid:
        opt = compute_isoflop_optimal(params, C)
        boot_opts = [compute_isoflop_optimal(theta_to_params(th), C) for th in boot_thetas]
        n_lo, n_hi = summarize_ci(np.array([o["N_opt"] for o in boot_opts]))
        d_lo, d_hi = summarize_ci(np.array([o["D_opt"] for o in boot_opts]))
        r_lo, r_hi = summarize_ci(np.array([o["D_over_N_opt"] for o in boot_opts]))
        opt.update(
            {
                "N_opt_ci95": [n_lo, n_hi],
                "D_opt_ci95": [d_lo, d_hi],
                "D_over_N_ci95": [r_lo, r_hi],
            }
        )
        isoflop_report.append(opt)
        print(
            f"  C={C:.2e} | N*={opt['N_opt']/1e6:7.2f}M [{n_lo/1e6:.2f}M, {n_hi/1e6:.2f}M] | "
            f"D*={opt['D_opt']/1e9:6.3f}B [{d_lo/1e9:.3f}B, {d_hi/1e9:.3f}B] | "
            f"D*/N*={opt['D_over_N_opt']:5.1f} | L*={opt['L_opt']:.4f}"
        )

    report = {
        "n_col": args.n_col,
        "l_col": args.l_col,
        "n_points": int(len(N)),
        "huber_delta": args.huber_delta,
        "best_cost": best_cost,
        "parameters": param_report,
        "fit_metrics": fit_metrics,
        "leave_largest_model_out": lmo_report,
        "extrapolation_4x": extrap_report,
        "isoflop_optimal": isoflop_report,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved scaling law report to {args.out_json}")


if __name__ == "__main__":
    main()