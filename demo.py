"""
demo.py
Interactive & CLI defense-demo script for Project 10:
  1. checks : Run live A.1-A.4 unit & sanity checks (bpe, minhash_lsh, model, scaling_law)
  2. plots  : Regenerate report/figures/*.png and display C.5 / D.5 summary metrics
  3. gen    : Live Vietnamese text generation (T=0.0 vs sampling T>0) with 50m_dedup (or chosen ckpt)
  4. ab     : Side-by-side A/B comparison (25m_dedup vs 25m_nondedup) on test BPB & generation
  5. scale  : Side-by-side generation across 5m -> 12m -> 25m -> 50m -> 200m checkpoints
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

RUNS_DIR = ROOT / "project-10-runs"
SP_MODEL_PATH = ROOT / "project-10-data" / "tokenizers" / "sp_unigram_16k.model"
TEST_BIN_PATH = ROOT / "project-10-data" / "tokenized" / "sp_unigram_16k" / "dedup_test.bin"
RESULTS_DIR = ROOT / "report" / "report_results"
FIGURES_DIR = ROOT / "report" / "figures"

DEFAULT_PROMPT = "Việt Nam là một quốc gia"
BYTES_PER_TOKEN_TEST = 4.281974

MODEL_CHOICES = ("5m_dedup", "12m_dedup", "25m_dedup", "25m_nondedup", "50m_dedup", "200m_dedup")

_MODEL_CACHE: Dict[str, Tuple[Any, Dict[str, Any], Any]] = {}
_SP_CACHE: Optional[Any] = None


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _banner(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}", flush=True)


def _get_sp():
    global _SP_CACHE
    if _SP_CACHE is not None:
        return _SP_CACHE
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("Thiếu thư viện `sentencepiece`. Cài đặt bằng: pip install sentencepiece") from exc
    if not SP_MODEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy tokenizer: {SP_MODEL_PATH}")
    sp = spm.SentencePieceProcessor()
    sp.load(str(SP_MODEL_PATH))
    _SP_CACHE = sp
    return sp


def _resolve_ckpt_path(run_name: str) -> Optional[Path]:
    run_dir = RUNS_DIR / run_name
    if not run_dir.exists():
        return None
    candidates = [
        run_dir / "best.pt",
        *sorted(run_dir.glob("best-*.pt")),
        run_dir / "latest.pt",
        *sorted(run_dir.glob("latest-*.pt")),
    ]
    return next((p for p in candidates if p.is_file()), None)


def _load_ckpt_model(run_name: str):
    if run_name in _MODEL_CACHE:
        return _MODEL_CACHE[run_name]
    try:
        import torch
        from eval_d5 import load_model_from_checkpoint
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu `torch` (hoặc phụ thuộc của `src/eval_d5.py`). Cài đặt bằng: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu"
        ) from exc

    ckpt_path = _resolve_ckpt_path(run_name)
    if ckpt_path is None:
        raise FileNotFoundError(f"Không tìm thấy checkpoint cho `{run_name}` trong {RUNS_DIR}")

    device = torch.device("cpu")
    model, ckpt = load_model_from_checkpoint(str(ckpt_path), device)
    _MODEL_CACHE[run_name] = (model, ckpt, device)
    return model, ckpt, device


def _generate_continuation(
    model: Any,
    device: Any,
    sp: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    seed: int = 42,
) -> Tuple[str, int, float]:
    import torch

    torch.manual_seed(seed)
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()

    prompt_ids = sp.encode(prompt, out_type=int)
    prefix_ids = ([bos_id] if bos_id >= 0 else []) + prompt_ids
    max_ctx = model.cfg.max_seq_len
    if len(prefix_ids) > max_ctx:
        prefix_ids = prefix_ids[-max_ctx:]

    idx = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    t0 = time.perf_counter()
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k if temperature > 0.0 else None,
    )
    elapsed = time.perf_counter() - t0

    gen_ids: List[int] = out[0, len(prefix_ids) :].tolist()
    stopped_eos = False
    if eos_id >= 0 and eos_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(eos_id)]
        stopped_eos = True

    full_ids = prompt_ids + gen_ids
    decoded_full = sp.decode(full_ids)
    decoded_prompt = sp.decode(prompt_ids)
    if decoded_full.startswith(decoded_prompt):
        cont_text = decoded_full[len(decoded_prompt) :]
    else:
        cont_text = sp.decode(gen_ids)
    if stopped_eos:
        cont_text += " <EOS>"
    return cont_text, len(gen_ids), elapsed


def run_checks() -> None:
    _banner("MODE 1: CHẠY KIỂM CHỨNG PHẦN A")
    commands = [
        ("A.1 Byte-level BPE (src/bpe.py)", [sys.executable, str(SRC_DIR / "bpe.py")]),
        ("A.2 MinHash-LSH (src/minhash_lsh.py)", [sys.executable, str(SRC_DIR / "minhash_lsh.py")]),
        ("A.3 CausalLM PyTorch Checks (src/model.py)", [sys.executable, str(SRC_DIR / "model.py")]),
        (
            "A.4 Scaling Law Recovery (src/scaling_law.py --sanity_check)",
            [sys.executable, str(SRC_DIR / "scaling_law.py"), "--sanity_check"],
        ),
    ]
    summary = []
    for label, cmd in commands:
        print(f"\n>>> {label}", flush=True)
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=str(ROOT), check=False)
        dt = time.perf_counter() - t0
        status = "PASS" if res.returncode == 0 else f"FAIL (code={res.returncode})"
        summary.append((label, status, dt))

    print("\n--- TỔNG KẾT KIỂM CHỨNG ---")
    for label, status, dt in summary:
        print(f"  [{status:4s}] {label} ({dt:.2f}s)")


def run_plots_and_tables() -> None:
    _banner("MODE 2: TÁI TẠO ĐỒ THỊ BÁO CÁO & IN BẢNG SỐ LIỆU C.5 / D.5")
    t0 = time.perf_counter()
    res = subprocess.run([sys.executable, str(SRC_DIR / "plot_report.py")], cwd=str(ROOT), check=False)
    dt = time.perf_counter() - t0
    print(f"plot_report.py exit={res.returncode} ({dt:.2f}s)")
    for fig_name in ("scaling_law_fit.png", "d5_dedup_comparison.png"):
        p = FIGURES_DIR / fig_name
        exists = "OK" if p.exists() else "MISSING"
        size_kb = p.stat().st_size / 1024 if p.exists() else 0.0
        print(f"  [{exists}] {p.relative_to(ROOT)} ({size_kb:.1f} KB)")

    sl_path = RESULTS_DIR / "scaling_law_total.json"
    if sl_path.exists():
        sl = json.loads(sl_path.read_text(encoding="utf-8"))
        par = sl["parameters"]
        fm = sl["fit_metrics"]
        lmo = sl["leave_largest_model_out"]["held_out_metrics"]
        ex0, ex3 = sl["extrapolation_4x"][0], sl["extrapolation_4x"][-1]
        print("\n[C.5 Scaling Law (N_total, n=48 điểm)]")
        print(
            f"  E={par['E']['estimate']:.4f}, alpha={par['alpha']['estimate']:.4f}, "
            f"beta={par['beta']['estimate']:.4f} | RMSE={fm['rmse']:.4f}, R^2_log={fm['r2_log_space']:.4f}"
        )
        print(f"  LMO (50m held-out): mean_rel_err={lmo['mean_rel_err_pct']:.2f}%, RMSE={lmo['rmse']:.4f}")
        print(
            f"  4x Extrap (196.16M): D=200.02M -> {ex0['pred_loss']:.4f} "
            f"[{ex0['ci95_low']:.4f}; {ex0['ci95_high']:.4f}] | "
            f"D=3.92B -> {ex3['pred_loss']:.4f} [{ex3['ci95_low']:.4f}; {ex3['ci95_high']:.4f}]"
        )

    ex_path = RESULTS_DIR / "extrapolation_200m_check.json"
    if ex_path.exists():
        ex_cmp = json.loads(ex_path.read_text(encoding="utf-8"))["comparison_n_total_at_d_200m"]
        print(
            f"  200m Observed (D=200.02M): L_obs={ex_cmp['l_obs']:.4f} | "
            f"rel_err={ex_cmp['rel_error_pct']:.2f}% | in_ci95={ex_cmp['in_ci95']}"
        )

    rep_path = RESULTS_DIR / "reproducibility_5seeds.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))["summary"]
        print(
            f"  5-seed Repro (5m, n=5): val_loss={rep['best_val_loss']['mean']:.4f} ± "
            f"{rep['best_val_loss']['std_ddof1']:.4f} | val_bpb={rep['best_val_bpb']['mean']:.4f} ± "
            f"{rep['best_val_bpb']['std_ddof1']:.4f}"
        )

    eval_files = [
        ("5m_dedup", "eval_d5_5m.json", "dedup"),
        ("12m_dedup", "eval_d5_12m.json", "dedup"),
        ("25m_dedup", "eval_d5_25m_ab.json", "dedup"),
        ("25m_nondedup", "eval_d5_25m_ab.json", "nondedup"),
        ("50m_dedup", "eval_d5_50m.json", "dedup"),
        ("200m_dedup", "eval_d5_200m.json", "dedup"),
    ]
    print("\n[D.5 Bảng đánh giá thực nghiệm các checkpoint best.pt]")
    print(f"  {'Model':<14} {'TestLoss':>9} {'TestBPB':>9} {'TestPPL':>9} {'Cloze%':>8} {'Mem50/50%':>10} {'MeanLCP':>9}")
    for name, fname, key in eval_files:
        fp = RESULTS_DIR / fname
        if not fp.exists():
            continue
        m = json.loads(fp.read_text(encoding="utf-8"))["models"][key]
        tb = m["test_bpb"]
        cl = m["vietnamese_cloze"]
        mm = m["memorization"]
        print(
            f"  {name:<14} {tb['test_loss_nats']:>9.4f} {tb['test_bpb']:>9.4f} "
            f"{tb['test_ppl']:>9.2f} {cl['cloze_acc_byte_norm']*100:>7.2f}% "
            f"{mm['verbatim_exact_50_rate']*100:>9.2f}% {mm['mean_longest_common_prefix']:>9.2f}"
        )


def run_generate(
    run_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
) -> None:
    _banner(f"MODE 3: SINH VĂN BẢN TIẾNG VIỆT ({run_name}) & HIỆU ỨNG NHIỆT ĐỘ T")
    sp = _get_sp()
    model, ckpt, device = _load_ckpt_model(run_name)
    counts = model.count_parameters()
    print(
        f"Checkpoint: {run_name} | step={ckpt.get('step')} | "
        f"tokens_seen={ckpt.get('tokens_seen', 0):,} | params={counts['total']:,}"
    )
    print(f"Prompt ({len(sp.encode(prompt))} tokens): {prompt!r}\n")

    cont_greedy, n_tok0, dt0 = _generate_continuation(
        model, device, sp, prompt, max_new_tokens=max_tokens, temperature=0.0, top_k=None
    )
    print(f"[T = 0.0 (Greedy / Tham lam, {n_tok0} tok trong {dt0:.2f}s)]")
    print(f"  {prompt}{cont_greedy}\n")

    samp_temp = temperature if temperature > 0.0 else 0.8
    cont_samp, n_tok1, dt1 = _generate_continuation(
        model, device, sp, prompt, max_new_tokens=max_tokens, temperature=samp_temp, top_k=top_k
    )
    print(f"[T = {samp_temp:.1f}, top_k = {top_k} (Sampling / Entropy cao hơn, {n_tok1} tok trong {dt1:.2f}s)]")
    print(f"  {prompt}{cont_samp}")


def run_ab_comparison(prompt: str, max_tokens: int, test_batches: int) -> None:
    _banner("MODE 4: ĐỐI CHỨNG 25m_dedup vs 25m_nondedup")
    from eval_d5 import eval_test_bpb

    sp = _get_sp()
    has_test_bin = TEST_BIN_PATH.exists()

    for run_name in ("25m_dedup", "25m_nondedup"):
        model, ckpt, device = _load_ckpt_model(run_name)
        print(f"\n--- {run_name} (step={ckpt.get('step')}, tokens_seen={ckpt.get('tokens_seen', 0):,}) ---")
        if has_test_bin and test_batches > 0:
            t0 = time.perf_counter()
            res = eval_test_bpb(
                model,
                str(TEST_BIN_PATH),
                bytes_per_token=BYTES_PER_TOKEN_TEST,
                device=device,
                batch_size=8,
                max_batches=test_batches,
            )
            dt = time.perf_counter() - t0
            print(
                f"  Live test spot-check ({res['test_tokens_evaluated']:,} tokens, {dt:.2f}s): "
                f"loss={res['test_loss_nats']:.4f}, BPB={res['test_bpb']:.4f}, PPL={res['test_ppl']:.2f}"
            )
        cont, _, dt_g = _generate_continuation(
            model, device, sp, prompt, max_new_tokens=max_tokens, temperature=0.0, top_k=None
        )
        print(f"  Greedy (T=0.0, {dt_g:.2f}s): {prompt}{cont}")

    ab_path = RESULTS_DIR / "eval_d5_25m_ab.json"
    if ab_path.exists():
        ab = json.loads(ab_path.read_text(encoding="utf-8"))["models"]
        d, nd = ab["dedup"], ab["nondedup"]
        print("\n--- KẾT QUẢ FULL TEST (report/report_results/eval_d5_25m_ab.json) ---")
        print(
            f"  25m_dedup   : Test BPB={d['test_bpb']['test_bpb']:.4f} (PPL={d['test_bpb']['test_ppl']:.2f}) | "
            f"Exact 50/50={d['memorization']['verbatim_exact_50_rate']*100:.2f}% | "
            f"LCP>=20={d['memorization']['lcp_ge_20_rate']*100:.2f}%"
        )
        print(
            f"  25m_nondedup: Test BPB={nd['test_bpb']['test_bpb']:.4f} (PPL={nd['test_bpb']['test_ppl']:.2f}) | "
            f"Exact 50/50={nd['memorization']['verbatim_exact_50_rate']*100:.2f}% | "
            f"LCP>=20={nd['memorization']['lcp_ge_20_rate']*100:.2f}%"
        )


def run_scale_compare(prompt: str, max_tokens: int, temperature: float = 0.7, top_k: int = 40) -> None:
    models = ["5m_dedup", "12m_dedup", "25m_dedup", "50m_dedup"]
    if _resolve_ckpt_path("200m_dedup") is not None:
        models.append("200m_dedup")
    _banner(f"MODE 5: SO SÁNH SINH VĂN BẢN QUY MÔ ({' - '.join(m.split('_')[0] for m in models)})")
    sp = _get_sp()
    temp_desc = f"T = {temperature:.1f}, top_k = {top_k}" if temperature > 0.0 else "T = 0.0 (Greedy)"
    print(f"Prompt: {prompt!r} ({temp_desc}, max_new_tokens = {max_tokens})\n")
    for run_name in models:
        model, ckpt, device = _load_ckpt_model(run_name)
        n_tot = model.count_parameters()["total"]
        cont, _, dt = _generate_continuation(
            model,
            device,
            sp,
            prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k if temperature > 0.0 else None,
        )
        compact_cont = " ".join(cont.replace("\r\n", "\n").replace("\n", " ").split())
        if cont.startswith((" ", "\n")) and compact_cont:
            compact_cont = " " + compact_cont
        print(f"[{run_name:<10} | {n_tot/1e6:>6.2f}M | step {ckpt.get('step'):<4} | {dt:.2f}s]")
        print(f"  {prompt}{compact_cont}\n")


def _interactive_loop(default_args: argparse.Namespace) -> None:
    while True:
        _banner("MENU DEMO TIẾNG VIỆT LLM & SCALING LAW")
        print("  1. Chạy kiểm chứng Phần A (BPE, MinHash-LSH, CausalLM, Scaling Law)")
        print("  2. Tạo 2 biểu đồ báo cáo & in bảng")
        print("  3. Sinh văn bản tiếng Việt (50m_dedup: T=0.0 vs Sampling T>0)")
        print("  4. 25m_dedup vs 25m_nondedup (Test BPB & Sinh chữ)")
        print("  5. So sánh chất lượng sinh chữ: 5m -> 12m -> 25m -> 50m -> 200m")
        print("  0. Thoát")
        choice = input("\nChọn mục (0-5): ").strip()

        try:
            if choice == "0":
                print("Kết thúc demo.")
                break
            elif choice == "1":
                run_checks()
            elif choice == "2":
                run_plots_and_tables()
            elif choice == "3":
                p = input(f"Nhập prompt tiếng Việt [Enter = '{default_args.prompt}']: ").strip()
                run_generate(
                    default_args.model,
                    p or default_args.prompt,
                    default_args.max_tokens,
                    0.8 if default_args.temp is None else default_args.temp,
                    default_args.top_k,
                )
            elif choice == "4":
                p = input(f"Nhập prompt thử A/B [Enter = '{default_args.prompt}']: ").strip()
                run_ab_comparison(p or default_args.prompt, default_args.max_tokens, default_args.test_batches)
            elif choice == "5":
                p = input(f"Nhập prompt so sánh theo quy mô [Enter = '{default_args.prompt}']: ").strip()
                run_scale_compare(
                    p or default_args.prompt,
                    default_args.max_tokens,
                    0.7 if default_args.temp is None else default_args.temp,
                    default_args.top_k,
                )
            else:
                print("Lựa chọn không hợp lệ, vui lòng nhập số từ 0 đến 5.")
        except Exception as exc:
            print(f"\n[LỖI] {exc}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive & CLI demo for Project 10")
    p.add_argument("--mode", choices=["checks", "plots", "gen", "ab", "scale"], default=None)
    p.add_argument("--model", choices=list(MODEL_CHOICES), default="50m_dedup")
    p.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--temp", type=float, default=None, help="Sampling temperature (default: 0.8 for gen, 0.7 for scale)")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--test-batches", type=int, default=4, help="Batches for live D.5 spot-check in ab mode")
    return p.parse_args()


def main() -> None:
    _configure_stdio()
    args = parse_args()
    if args.mode is None:
        _interactive_loop(args)
        return

    if args.mode == "checks":
        run_checks()
    elif args.mode == "plots":
        run_plots_and_tables()
    elif args.mode == "gen":
        run_generate(args.model, args.prompt, args.max_tokens, 0.8 if args.temp is None else args.temp, args.top_k)
    elif args.mode == "ab":
        run_ab_comparison(args.prompt, args.max_tokens, args.test_batches)
    elif args.mode == "scale":
        run_scale_compare(args.prompt, args.max_tokens, 0.7 if args.temp is None else args.temp, args.top_k)


if __name__ == "__main__":
    main()
