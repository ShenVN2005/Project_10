"""
src/train.py
From-scratch training loop for CausalLM reading np.memmap uint16 .bin datasets.
Features:
- AdamW with weight decay only on 2D weights (norms/biases excluded, tied weights deduplicated)
- Linear warmup + cosine decay LR schedule
- Gradient accumulation + gradient norm clipping (1.0)
- Mixed precision (torch.amp bf16/fp16 with proper GradScaler gating)
- Deterministic seeding & atomic checkpoint save/resume (Google Drive friendly)
- Log-spaced token budget D evaluation logging (val_loss, val_bpb, val_ppl) to CSV & JSONL
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from model import MODEL_CONFIGS, CausalLM, ModelConfig, get_model_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_meta(meta_path: str) -> Dict:
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


class MemmapBlockLoader:
    """
    Deterministic non-overlapping block sampler over a uint16 np.memmap .bin file.
    Each block has length (seq_len + 1) to form (inputs, targets) shifted by 1.
    """

    def __init__(
        self,
        bin_path: str,
        seq_len: int,
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.block_len = seq_len + 1
        self.seed = seed
        self.shuffle = shuffle

        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.n_blocks = self.n_tokens // self.block_len
        if self.n_blocks == 0:
            raise ValueError(
                f"Dataset {bin_path} has only {self.n_tokens} tokens, fewer than seq_len+1 ({self.block_len})."
            )

        self._epoch = 0
        self._cursor = 0
        self._perm = self._make_perm(0)

    def _make_perm(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.n_blocks, dtype=np.int64)
        rng = np.random.default_rng(self.seed + epoch * 10007)
        return rng.permutation(self.n_blocks)

    def set_position(self, blocks_consumed: int) -> None:
        """Fast-forward deterministically to exact block position for checkpoint resume."""
        self._epoch = blocks_consumed // self.n_blocks
        self._cursor = blocks_consumed % self.n_blocks
        self._perm = self._make_perm(self._epoch)

    def next_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)

        for i in range(batch_size):
            if self._cursor >= self.n_blocks:
                self._epoch += 1
                self._cursor = 0
                self._perm = self._make_perm(self._epoch)
            blk_idx = int(self._perm[self._cursor])
            self._cursor += 1
            start = blk_idx * self.block_len
            chunk = np.asarray(self.data[start : start + self.block_len], dtype=np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]

        x_t = torch.from_numpy(xs).to(device, non_blocking=True)
        y_t = torch.from_numpy(ys).to(device, non_blocking=True)
        return x_t, y_t


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Apply weight decay ONLY to 2D+ parameters (Linear/Embedding), never norms/biases."""
    decay_params = []
    no_decay_params = []
    seen = set()

    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = torch.cuda.is_available() and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    return torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=betas,
        eps=eps,
        fused=use_fused,
    )


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def build_log_spaced_eval_steps(
    max_steps: int,
    tokens_per_step: int,
    min_eval_tokens: int,
    num_points: int,
) -> set:
    """Compute optimizer steps corresponding to log-spaced token budgets D."""
    min_step = max(1, math.ceil(min_eval_tokens / tokens_per_step))
    if min_step >= max_steps:
        return {max_steps}
    raw_steps = np.geomspace(min_step, max_steps, num=num_points)
    eval_steps = {int(round(s)) for s in raw_steps}
    eval_steps.add(max_steps)
    return {s for s in eval_steps if 1 <= s <= max_steps}


@torch.no_grad()
def evaluate_validation(
    model: CausalLM,
    val_bin_path: str,
    seq_len: int,
    batch_size: int,
    max_val_batches: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    bytes_per_token: float,
) -> Dict[str, float]:
    """Deterministic sequential evaluation over validation memmap."""
    model.eval()
    loader = MemmapBlockLoader(val_bin_path, seq_len=seq_len, shuffle=False)
    n_batches = min(max_val_batches, loader.n_blocks // batch_size)
    if n_batches == 0:
        raise ValueError("Validation dataset is too small for a single batch.")

    total_loss = 0.0
    total_tokens = 0
    device_type = device.type

    for _ in range(n_batches):
        x, y = loader.next_batch(batch_size, device)
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y)
        n_tok = y.numel()
        total_loss += loss.item() * n_tok
        total_tokens += n_tok

    avg_loss = total_loss / total_tokens
    val_bpb = avg_loss / (math.log(2.0) * bytes_per_token)
    val_ppl = math.exp(min(avg_loss, 20.0))
    model.train()
    return {
        "val_loss": avg_loss,
        "val_bpb": val_bpb,
        "val_ppl": val_ppl,
        "val_tokens": total_tokens,
    }


def save_checkpoint_atomic(state: Dict, ckpt_path: Path) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_path)


def append_log_row(row: Dict, csv_path: Path, jsonl_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        f_csv.flush()

    with open(jsonl_path, "a", encoding="utf-8") as f_jsonl:
        f_jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
        f_jsonl.flush()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CausalLM from scratch on uint16 memmap .bin data")
    p.add_argument("--model_size", type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    p.add_argument("--train_bin", type=str, required=True)
    p.add_argument("--val_bin", type=str, required=True)
    p.add_argument("--meta_json", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True, help="Output dir (e.g. /content/drive/MyDrive/runs/50m_dedup)")
    p.add_argument("--run_name", type=str, default=None)

    # Sequence & token budget
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--max_tokens", type=int, required=True, help="Total training token budget D")
    p.add_argument("--micro_batch_size", type=int, default=16)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)

    # Optimization
    p.add_argument("--max_lr", type=float, default=6e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--seed", type=int, default=42)

    # Evaluation & checkpointing
    p.add_argument("--min_eval_tokens", type=int, default=1_000_000)
    p.add_argument("--num_log_evals", type=int, default=12)
    p.add_argument("--val_batch_size", type=int, default=16)
    p.add_argument("--max_val_batches", type=int, default=100)
    p.add_argument("--save_every_eval", action="store_true", help="Save latest checkpoint at every eval point")
    p.add_argument("--resume", action="store_true", help="Resume from latest.pt in out_dir if present")
    return p.parse_args()


def resolve_precision(precision: str, device: torch.device) -> Tuple[bool, torch.dtype]:
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but not supported on this GPU; use fp16 or auto.")
        return True, torch.bfloat16
    if precision == "fp16":
        return True, torch.float16
    # auto
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = resolve_precision(args.precision, device)

    meta = load_meta(args.meta_json)
    vocab_size = int(meta.get("vocab_size", 16000))
    val_bpt = float(
        meta.get("val_bytes_per_token")
        or meta.get("bytes_per_token")
        or meta["dedup"]["val"]["bytes_per_token"]
    )
    cfg = get_model_config(
        args.model_size,
        vocab_size=vocab_size,
        max_seq_len=args.seq_len,
        dropout=args.dropout,
    )
    model = CausalLM(cfg).to(device)
    param_counts = model.count_parameters()

    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.seq_len
    max_steps = math.ceil(args.max_tokens / tokens_per_step)
    warmup_steps = max(1, int(round(max_steps * args.warmup_ratio)))
    min_lr = args.max_lr * args.min_lr_ratio

    optimizer = build_optimizer(model, lr=args.max_lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=(use_amp and amp_dtype == torch.float16),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"{args.model_size}_D{args.max_tokens}"
    latest_ckpt = out_dir / "latest.pt"
    best_ckpt = out_dir / "best.pt"
    csv_log = out_dir / "eval_log.csv"
    jsonl_log = out_dir / "eval_log.jsonl"

    train_loader = MemmapBlockLoader(args.train_bin, seq_len=args.seq_len, seed=args.seed, shuffle=True)

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    if args.resume and latest_ckpt.exists():
        print(f"Resuming from checkpoint: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        blocks_consumed = start_step * args.micro_batch_size * args.grad_accum_steps
        train_loader.set_position(blocks_consumed)
        print(f"Resumed at step {start_step}/{max_steps} (tokens_seen={tokens_seen:,})")

    eval_steps = build_log_spaced_eval_steps(
        max_steps=max_steps,
        tokens_per_step=tokens_per_step,
        min_eval_tokens=args.min_eval_tokens,
        num_points=args.num_log_evals,
    )

    print(
        f"[{run_name}] device={device} amp={amp_dtype if use_amp else 'fp32'} "
        f"N_total={param_counts['total']:,} N_non_emb={param_counts['non_embedding']:,} "
        f"tokens/step={tokens_per_step:,} max_steps={max_steps:,} eval_points={len(eval_steps)}"
    )

    model.train()
    t_start = time.time()
    t_last = t_start
    running_train_loss = 0.0
    running_steps = 0

    for step in range(start_step + 1, max_steps + 1):
        lr = get_lr(step - 1, max_steps, args.max_lr, min_lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum_steps):
            x, y = train_loader.next_batch(args.micro_batch_size, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
                scaled_loss = loss / args.grad_accum_steps
            scaler.scale(scaled_loss).backward()
            step_loss += loss.item() / args.grad_accum_steps

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        scaler.step(optimizer)
        scaler.update()

        tokens_seen += tokens_per_step
        running_train_loss += step_loss
        running_steps += 1

        if step % 50 == 0 or step == 1:
            dt = max(1e-6, time.time() - t_last)
            tok_sec = (tokens_per_step * (1 if step == 1 else 50)) / dt
            print(
                f"step {step:>6}/{max_steps} | D={tokens_seen:>11,} | "
                f"train_loss={step_loss:.4f} | lr={lr:.2e} | gnorm={grad_norm:.2f} | {tok_sec:,.0f} tok/s"
            )
            t_last = time.time()

        if step in eval_steps:
            val_metrics = evaluate_validation(
                model=model,
                val_bin_path=args.val_bin,
                seq_len=args.seq_len,
                batch_size=args.val_batch_size,
                max_val_batches=args.max_val_batches,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                bytes_per_token=val_bpt,
            )
            avg_train_loss = running_train_loss / max(1, running_steps)
            running_train_loss = 0.0
            running_steps = 0

            elapsed = time.time() - t_start
            row = {
                "run_name": run_name,
                "model_size": args.model_size,
                "n_params_total": param_counts["total"],
                "n_params_non_emb": param_counts["non_embedding"],
                "step": step,
                "tokens_seen": tokens_seen,
                "flops_total": 6.0 * param_counts["total"] * tokens_seen,
                "flops_non_emb": 6.0 * param_counts["non_embedding"] * tokens_seen,
                "train_loss": round(avg_train_loss, 6),
                "val_loss": round(val_metrics["val_loss"], 6),
                "val_bpb": round(val_metrics["val_bpb"], 6),
                "val_ppl": round(val_metrics["val_ppl"], 4),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "elapsed_sec": round(elapsed, 2),
            }
            append_log_row(row, csv_log, jsonl_log)
            print(
                f"[EVAL] step={step} D={tokens_seen:,} | val_loss={val_metrics['val_loss']:.4f} | "
                f"val_bpb={val_metrics['val_bpb']:.4f} | val_ppl={val_metrics['val_ppl']:.2f}"
            )

            ckpt_state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "tokens_seen": tokens_seen,
                "best_val_loss": min(best_val_loss, val_metrics["val_loss"]),
                "model_config": cfg.to_dict(),
                "args": vars(args),
            }
            if args.save_every_eval or step == max_steps:
                save_checkpoint_atomic(ckpt_state, latest_ckpt)
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                save_checkpoint_atomic(ckpt_state, best_ckpt)

    print(f"Training completed. Best val_loss={best_val_loss:.4f}. Logs saved to {csv_log}")


if __name__ == "__main__":
    main()