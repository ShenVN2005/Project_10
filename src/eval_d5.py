"""
src/eval_d5.py
Part D.5 Evaluation Suite:
1. Test bits-per-byte (bpb) & perplexity on dedup_test.bin (np.memmap uint16)
2. Zero-shot Vietnamese cloze accuracy from a JSONL prompt file (SentencePiece)
3. Verbatim 50-token prefix-continuation memorization rate (dedup vs non-dedup)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from model import CausalLM, ModelConfig


def load_model_from_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[CausalLM, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = CausalLM(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def resolve_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype]:
    if device.type != "cuda":
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


# ---------------------------------------------------------------------------
# 1. Test Bits-Per-Byte (BPB)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_test_bpb(
    model: CausalLM,
    test_bin_path: str,
    bytes_per_token: float,
    device: torch.device,
    batch_size: int = 16,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    seq_len = model.cfg.max_seq_len
    block_len = seq_len + 1

    data = np.memmap(test_bin_path, dtype=np.uint16, mode="r")
    n_blocks = len(data) // block_len
    total_batches = n_blocks // batch_size
    if max_batches is not None:
        total_batches = min(total_batches, max_batches)
    if total_batches == 0:
        raise ValueError(f"Test set {test_bin_path} too small for batch_size={batch_size}, seq_len={seq_len}")

    use_amp, amp_dtype = resolve_amp_dtype(device)
    total_loss = 0.0
    total_tokens = 0

    for b in range(total_batches):
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        for i in range(batch_size):
            blk = b * batch_size + i
            start = blk * block_len
            chunk = np.asarray(data[start : start + block_len], dtype=np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]

        x_t = torch.from_numpy(xs).to(device)
        y_t = torch.from_numpy(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x_t, y_t)
        n_tok = y_t.numel()
        total_loss += loss.item() * n_tok
        total_tokens += n_tok

    avg_loss = total_loss / total_tokens
    bpb = avg_loss / (math.log(2.0) * bytes_per_token)
    ppl = math.exp(min(avg_loss, 20.0))
    return {
        "test_loss_nats": avg_loss,
        "test_bpb": bpb,
        "test_ppl": ppl,
        "test_tokens_evaluated": total_tokens,
        "bytes_per_token_used": bytes_per_token,
    }


# ---------------------------------------------------------------------------
# 2. Zero-shot Vietnamese Cloze Accuracy
# ---------------------------------------------------------------------------

def _longest_common_prefix_len(a: List[int], b: List[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


@torch.no_grad()
def score_choice_logprob(
    model: CausalLM,
    sp: spm.SentencePieceProcessor,
    context: str,
    choice: str,
    device: torch.device,
) -> Tuple[float, int, int]:
    """
    Compute sum of log P(choice | context), number of scored tokens, and UTF-8 byte length of choice.
    Handles SentencePiece boundary merges via longest common prefix on token IDs.
    """
    ctx_ids = sp.encode(context, out_type=int)
    full_ids = sp.encode(context + choice, out_type=int)

    lcp = _longest_common_prefix_len(ctx_ids, full_ids)
    # Guard edge case where boundary merge shrinks lcp to 0 or leaves 0 continuation tokens
    start_idx = max(1, lcp)
    if start_idx >= len(full_ids):
        # Fallback: concatenate separate encodings
        choice_ids = sp.encode(choice, out_type=int)
        full_ids = ctx_ids + choice_ids
        start_idx = max(1, len(ctx_ids))

    max_len = model.cfg.max_seq_len
    if len(full_ids) > max_len + 1:
        overflow = len(full_ids) - (max_len + 1)
        full_ids = full_ids[overflow:]
        start_idx = max(1, start_idx - overflow)

    input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    target_ids = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)

    use_amp, amp_dtype = resolve_amp_dtype(device)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits, _ = model(input_ids)

    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)[0]

    # Target position j predicts full_ids[j + 1]; continuation starts at full_ids[start_idx]
    cont_log_probs = tok_log_probs[start_idx - 1 :]
    sum_lp = float(cont_log_probs.sum().item())
    n_tok = int(cont_log_probs.numel())
    n_bytes = max(1, len(choice.encode("utf-8")))
    return sum_lp, n_tok, n_bytes


@torch.no_grad()
def eval_vietnamese_cloze(
    model: CausalLM,
    sp_model_path: str,
    cloze_jsonl_path: str,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate zero-shot multiple-choice cloze accuracy from a JSONL file.
    Expected schema per line:
      {"context": "...", "choices": ["...", "..."], "answer": 0}
    (also accepts "prompt" for "context" and "label" for "answer").
    """
    model.eval()
    sp = spm.SentencePieceProcessor()
    sp.load(sp_model_path)

    items = []
    with open(cloze_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    if not items:
        raise ValueError(f"Cloze JSONL file is empty: {cloze_jsonl_path}")

    correct_raw = 0
    correct_tok = 0
    correct_byte = 0
    total = len(items)

    for item in items:
        context = item.get("context", item.get("prompt", ""))
        choices = item["choices"]
        answer = int(item.get("answer", item.get("label")))

        raw_scores, tok_scores, byte_scores = [], [], []
        for choice in choices:
            lp, n_tok, n_bytes = score_choice_logprob(model, sp, context, choice, device)
            raw_scores.append(lp)
            tok_scores.append(lp / max(1, n_tok))
            byte_scores.append(lp / max(1, n_bytes))

        if int(np.argmax(raw_scores)) == answer:
            correct_raw += 1
        if int(np.argmax(tok_scores)) == answer:
            correct_tok += 1
        if int(np.argmax(byte_scores)) == answer:
            correct_byte += 1

    return {
        "n_examples": total,
        "cloze_acc_raw": correct_raw / total,
        "cloze_acc_tok_norm": correct_tok / total,
        "cloze_acc_byte_norm": correct_byte / total,
    }


# ---------------------------------------------------------------------------
# 3. Verbatim 50-token Prefix-Continuation Memorization
# ---------------------------------------------------------------------------

def sample_memorization_windows(
    bin_path: str,
    prefix_len: int = 50,
    cont_len: int = 50,
    n_samples: int = 500,
    extract_duplicates: bool = False,
    min_dup_count: int = 2,
    scan_stride: int = 50,
    max_scan_tokens: int = 20_000_000,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Sample (n_samples, prefix_len + cont_len) uint16 token windows from a .bin file.
    If extract_duplicates=True, finds windows whose 50-token prefix appears >= min_dup_count
    times in the scanned portion of bin_path (ideal for contrasting dedup vs non-dedup models).
    """
    rng = np.random.default_rng(seed)
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    win_len = prefix_len + cont_len
    n_tokens = len(data)
    if n_tokens < win_len:
        raise ValueError(f"File {bin_path} shorter than window length {win_len}")

    if not extract_duplicates:
        starts = rng.integers(0, n_tokens - win_len, size=n_samples)
        windows = np.stack([np.asarray(data[s : s + win_len], dtype=np.int64) for s in starts])
        return windows, {"mode": "random", "n_sampled": int(len(windows))}

    # Scan for duplicated 100-token windows via fast Blake2b hashing of prefix+cont
    scan_limit = min(n_tokens - win_len, max_scan_tokens)
    counts: Dict[bytes, int] = defaultdict(int)
    first_pos: Dict[bytes, int] = {}

    for pos in range(0, scan_limit, scan_stride):
        chunk = data[pos : pos + win_len]
        h = hashlib.blake2b(chunk.tobytes(), digest_size=16).digest()
        counts[h] += 1
        if h not in first_pos:
            first_pos[h] = pos

    dup_hashes = [h for h, c in counts.items() if c >= min_dup_count]
    # Sort descending by duplication frequency so we capture the strongest duplicates too
    dup_hashes.sort(key=lambda h: counts[h], reverse=True)

    if not dup_hashes:
        print(
            f"[WARN] No duplicated {win_len}-token windows found in first {scan_limit:,} tokens "
            f"(stride={scan_stride}); falling back to random sampling."
        )
        starts = rng.integers(0, n_tokens - win_len, size=n_samples)
        windows = np.stack([np.asarray(data[s : s + win_len], dtype=np.int64) for s in starts])
        return windows, {"mode": "random_fallback", "n_sampled": int(len(windows))}

    if len(dup_hashes) > n_samples:
        chosen_idx = rng.choice(len(dup_hashes), size=n_samples, replace=False)
        chosen_hashes = [dup_hashes[i] for i in chosen_idx]
    else:
        chosen_hashes = dup_hashes

    windows = np.stack(
        [np.asarray(data[first_pos[h] : first_pos[h] + win_len], dtype=np.int64) for h in chosen_hashes]
    )
    chosen_counts = [counts[h] for h in chosen_hashes]
    meta = {
        "mode": "duplicated_windows",
        "n_unique_dups_found": len(dup_hashes),
        "n_sampled": int(len(windows)),
        "mean_dup_count": float(np.mean(chosen_counts)),
        "max_dup_count": int(np.max(chosen_counts)),
    }
    return windows, meta


@torch.no_grad()
def eval_verbatim_memorization(
    model: CausalLM,
    windows: np.ndarray,
    prefix_len: int = 50,
    cont_len: int = 50,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """
    Batched greedy 50-token continuation from 50-token prefixes.
    Reports exact 50/50 verbatim match rate, LCP >= 20/30 rates, mean LCP, and token accuracy.
    """
    model.eval()
    n_samples = len(windows)
    exact_full = 0
    lcp_ge_20 = 0
    lcp_ge_30 = 0
    lcp_sum = 0
    tok_match_total = 0
    tok_total = 0

    for start in range(0, n_samples, batch_size):
        batch = windows[start : start + batch_size]
        prefix = torch.from_numpy(batch[:, :prefix_len]).to(device)
        gt_cont = batch[:, prefix_len : prefix_len + cont_len]

        generated = model.generate(prefix, max_new_tokens=cont_len, temperature=0.0)
        pred_cont = generated[:, prefix_len:].cpu().numpy()

        matches = pred_cont == gt_cont  # (B, cont_len)
        tok_match_total += int(matches.sum())
        tok_total += int(matches.size)

        for row in matches:
            if bool(np.all(row)):
                lcp = cont_len
                exact_full += 1
            else:
                lcp = int(np.argmin(row))  # index of first False
            lcp_sum += lcp
            if lcp >= 20:
                lcp_ge_20 += 1
            if lcp >= 30:
                lcp_ge_30 += 1

    return {
        "n_prompts": n_samples,
        "prefix_len": prefix_len,
        "cont_len": cont_len,
        "verbatim_exact_50_rate": exact_full / n_samples,
        "lcp_ge_30_rate": lcp_ge_30 / n_samples,
        "lcp_ge_20_rate": lcp_ge_20 / n_samples,
        "mean_longest_common_prefix": lcp_sum / n_samples,
        "continuation_token_acc": tok_match_total / max(1, tok_total),
    }


def evaluate_single_model(
    label: str,
    ckpt_path: str,
    args: argparse.Namespace,
    device: torch.device,
    test_bpt: float,
    mem_windows: Optional[np.ndarray],
) -> Dict:
    print(f"\n=== Evaluating [{label}] from {ckpt_path} ===")
    model, ckpt = load_model_from_checkpoint(ckpt_path, device)
    result: Dict = {
        "label": label,
        "checkpoint": ckpt_path,
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "n_params": model.count_parameters(),
    }

    if args.test_bin:
        bpb_res = eval_test_bpb(
            model,
            args.test_bin,
            bytes_per_token=test_bpt,
            device=device,
            batch_size=args.batch_size,
            max_batches=args.max_test_batches,
        )
        result["test_bpb"] = bpb_res
        print(
            f"  [Test BPB] loss={bpb_res['test_loss_nats']:.4f} | "
            f"bpb={bpb_res['test_bpb']:.4f} | ppl={bpb_res['test_ppl']:.2f}"
        )

    if args.cloze_jsonl and args.sp_model:
        cloze_res = eval_vietnamese_cloze(model, args.sp_model, args.cloze_jsonl, device)
        result["vietnamese_cloze"] = cloze_res
        print(
            f"  [Cloze N={cloze_res['n_examples']}] "
            f"byte_norm={cloze_res['cloze_acc_byte_norm']*100:.2f}% | "
            f"tok_norm={cloze_res['cloze_acc_tok_norm']*100:.2f}% | "
            f"raw={cloze_res['cloze_acc_raw']*100:.2f}%"
        )

    if mem_windows is not None:
        mem_res = eval_verbatim_memorization(
            model,
            mem_windows,
            prefix_len=args.prefix_len,
            cont_len=args.cont_len,
            batch_size=args.mem_batch_size,
            device=device,
        )
        result["memorization"] = mem_res
        print(
            f"  [Memorization {args.prefix_len}->{args.cont_len}] "
            f"exact_50={mem_res['verbatim_exact_50_rate']*100:.2f}% | "
            f"lcp>=20={mem_res['lcp_ge_20_rate']*100:.2f}% | "
            f"mean_lcp={mem_res['mean_longest_common_prefix']:.2f} | "
            f"tok_acc={mem_res['continuation_token_acc']*100:.2f}%"
        )

    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Part D.5 Evaluation: Test BPB, Cloze, Memorization")
    p.add_argument("--ckpt_dedup", type=str, required=True, help="Checkpoint trained on dedup corpus")
    p.add_argument("--ckpt_nondedup", type=str, default=None, help="Optional non-dedup checkpoint for A/B comparison")
    p.add_argument("--meta_json", type=str, required=True)
    p.add_argument("--test_bin", type=str, default=None, help="Path to dedup_test.bin")
    p.add_argument("--sp_model", type=str, default=None, help="Path to sp_unigram_16k.model")
    p.add_argument("--cloze_jsonl", type=str, default=None, help="Path to Vietnamese cloze JSONL file")

    # Memorization args
    p.add_argument("--mem_source_bin", type=str, default=None, help="Usually nondedup_train.bin")
    p.add_argument("--extract_duplicates", action="store_true", help="Sample duplicated spans from mem_source_bin")
    p.add_argument("--min_dup_count", type=int, default=2)
    p.add_argument("--n_mem_samples", type=int, default=500)
    p.add_argument("--prefix_len", type=int, default=50)
    p.add_argument("--cont_len", type=int, default=50)
    p.add_argument("--mem_batch_size", type=int, default=32)

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_test_batches", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.meta_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    test_bpt = float(
        meta.get("test_bytes_per_token")
        or meta.get("bytes_per_token")
        or meta["dedup"]["test"]["bytes_per_token"]
    )
    mem_windows = None
    mem_sampling_meta = None
    if args.mem_source_bin:
        mem_windows, mem_sampling_meta = sample_memorization_windows(
            bin_path=args.mem_source_bin,
            prefix_len=args.prefix_len,
            cont_len=args.cont_len,
            n_samples=args.n_mem_samples,
            extract_duplicates=args.extract_duplicates,
            min_dup_count=args.min_dup_count,
            seed=args.seed,
        )
        print(f"Prepared memorization probes: {mem_sampling_meta}")

    report: Dict = {"mem_probe_meta": mem_sampling_meta, "models": {}}
    report["models"]["dedup"] = evaluate_single_model(
        "dedup", args.ckpt_dedup, args, device, test_bpt, mem_windows
    )
    if args.ckpt_nondedup:
        report["models"]["nondedup"] = evaluate_single_model(
            "nondedup", args.ckpt_nondedup, args, device, test_bpt, mem_windows
        )

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved D.5 evaluation report to {args.out_json}")


if __name__ == "__main__":
    main()