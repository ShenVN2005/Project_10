"""Part D.3: Vietnamese Tokenizer Benchmark.

Trains 6 SentencePiece tokenizers (BPE & Unigram at vocab sizes 8k, 16k, 32k) on the
training split of 03_corpus_dedup.jsonl and evaluates them alongside a multilingual
baseline (Qwen/Qwen2.5-0.5B) and optionally our scratch A.1 ByteLevelBPE on a strictly
held-out Vietnamese evaluation split.

Metrics computed:
  - Fertility (tokens per Vietnamese syllable & tokens per whitespace word)
  - Compression ratio (UTF-8 bytes per token) & chars per token
  - UNK token rate (%)
  - Round-trip exactness (%)
  - Encoding throughput (MB/s)
  - Per-source breakdown
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sentencepiece as spm


# Matches alphabetic Unicode runs (Vietnamese syllables once NFC-normalized).
VI_SYLLABLE_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def normalize_for_hash(text: str) -> bytes:
    """Canonical representation for deterministic split assignment and decontamination."""
    norm = unicodedata.normalize("NFC", text).strip()
    norm = re.sub(r"\s+", " ", norm)
    return norm.encode("utf-8")


def assign_split_hash(
    text: str,
    seed: int = 42,
    val_ratio: float = 0.02,
    test_ratio: float = 0.02,
) -> str:
    """Deterministic document-level split assignment (zero RAM overhead, streaming-safe).

    Identical documents always map to the same split.
    """
    h = hashlib.blake2b(
        normalize_for_hash(text),
        digest_size=8,
        person=f"split{seed:06d}".encode("ascii")[:16],
    ).digest()
    bucket = int.from_bytes(h, "little") / float(1 << 64)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def prepare_sp_train_and_eval_data(
    jsonl_path: Path,
    train_txt_path: Path,
    train_max_bytes: int,
    eval_docs_limit: int,
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    """Stream JSONL once to build:
      1) Plain-text training file (strictly from `train` split, capped at `train_max_bytes`)
      2) Held-out evaluation list of (source, text) strictly from `test` split.
    """
    rng = random.Random(seed)
    eval_docs: List[Tuple[str, str]] = []
    train_bytes_written = 0
    stats = {"total_docs": 0, "train_docs_used": 0, "eval_docs_seen": 0}

    # Reservoir sampling for eval docs so all sources/positions are uniformly represented
    with jsonl_path.open("r", encoding="utf-8") as fin, train_txt_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            if not text or not text.strip():
                continue
            source = str(obj.get("source", "unknown"))
            stats["total_docs"] += 1

            split = assign_split_hash(
                text, seed=seed, val_ratio=val_ratio, test_ratio=test_ratio
            )
            if split == "train":
                if train_bytes_written < train_max_bytes:
                    # SentencePiece trains line-by-line; write each non-empty line
                    for subline in text.splitlines():
                        subline = subline.strip()
                        if not subline:
                            continue
                        b = len(subline.encode("utf-8")) + 1
                        if train_bytes_written + b > train_max_bytes:
                            break
                        fout.write(subline + "\n")
                        train_bytes_written += b
                    stats["train_docs_used"] += 1
            elif split == "test":
                stats["eval_docs_seen"] += 1
                if len(eval_docs) < eval_docs_limit:
                    eval_docs.append((source, text))
                else:
                    j = rng.randint(0, stats["eval_docs_seen"] - 1)
                    if j < eval_docs_limit:
                        eval_docs[j] = (source, text)

    stats["train_bytes_written"] = train_bytes_written
    stats["eval_docs_sampled"] = len(eval_docs)
    return eval_docs, stats


def train_sentencepiece_model(
    train_txt_path: Path,
    model_prefix: Path,
    model_type: str,
    vocab_size: int,
    input_sentence_size: int,
    num_threads: int,
    split_digits: bool = True,
) -> Path:
    """Train a single SentencePiece model with byte fallback and identity normalization."""
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    model_file = Path(f"{model_prefix}.model")

    spm.SentencePieceTrainer.train(
        input=str(train_txt_path),
        model_prefix=str(model_prefix),
        model_type=model_type,
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        add_dummy_prefix=True,
        split_digits=split_digits,
        max_sentence_length=16384,
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=True,
        train_extremely_large_corpus=True,
        num_threads=num_threads,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
    )
    return model_file


def evaluate_tokenizer(
    name: str,
    vocab_size: int,
    encode_fn: Callable[[str], Sequence[int]],
    decode_fn: Callable[[Sequence[int]], str],
    unk_id: Optional[int],
    eval_docs: Sequence[Tuple[str, str]],
    roundtrip_check_docs: int = 500,
) -> Dict[str, object]:
    """Evaluate fertility, compression ratio, UNK rate, round-trip accuracy, and speed."""
    total_bytes = 0
    total_chars = 0
    total_tokens = 0
    total_syllables = 0
    total_ws_words = 0
    total_unks = 0

    per_source: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"bytes": 0, "tokens": 0, "syllables": 0, "ws_words": 0, "docs": 0}
    )

    rt_total = 0
    rt_exact = 0

    t0 = time.perf_counter()
    for idx, (source, text) in enumerate(eval_docs):
        n_bytes = len(text.encode("utf-8"))
        n_chars = len(text)
        # NFC-normalize ONLY for syllable counting so NFD combining marks don't split syllables
        nfc_text = unicodedata.normalize("NFC", text)
        n_syllables = len(VI_SYLLABLE_RE.findall(nfc_text))
        n_ws_words = len(text.split())

        ids = encode_fn(text)
        n_toks = len(ids)

        total_bytes += n_bytes
        total_chars += n_chars
        total_tokens += n_toks
        total_syllables += n_syllables
        total_ws_words += n_ws_words

        if unk_id is not None:
            total_unks += sum(1 for x in ids if x == unk_id)

        src = per_source[source]
        src["bytes"] += n_bytes
        src["tokens"] += n_toks
        src["syllables"] += n_syllables
        src["ws_words"] += n_ws_words
        src["docs"] += 1

        if idx < roundtrip_check_docs:
            rt_total += 1
            if decode_fn(ids) == text:
                rt_exact += 1

    elapsed = time.perf_counter() - t0
    mb_processed = total_bytes / (1024 * 1024)

    source_metrics = {}
    for src_name, s in sorted(per_source.items()):
        source_metrics[src_name] = {
            "docs": s["docs"],
            "fertility_syllable": round(s["tokens"] / max(s["syllables"], 1), 4),
            "fertility_ws_word": round(s["tokens"] / max(s["ws_words"], 1), 4),
            "compression_bytes_per_token": round(s["bytes"] / max(s["tokens"], 1), 4),
        }

    return {
        "name": name,
        "vocab_size": int(vocab_size),
        "total_docs": len(eval_docs),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "fertility_syllable": round(total_tokens / max(total_syllables, 1), 4),
        "fertility_ws_word": round(total_tokens / max(total_ws_words, 1), 4),
        "compression_bytes_per_token": round(total_bytes / max(total_tokens, 1), 4),
        "chars_per_token": round(total_chars / max(total_tokens, 1), 4),
        "unk_rate_pct": round(100.0 * total_unks / max(total_tokens, 1), 6),
        "roundtrip_exact_pct": round(100.0 * rt_exact / max(rt_total, 1), 2),
        "encode_mb_per_sec": round(mb_processed / max(elapsed, 1e-6), 2),
        "per_source": source_metrics,
    }


def print_summary_table(results: Sequence[Dict[str, object]]) -> None:
    header = (
        f"{'Tokenizer':<26} | {'Vocab':>7} | {'Fert(syl)':>9} | {'Fert(ws)':>8} | "
        f"{'Bytes/Tok':>9} | {'UNK%':>7} | {'RT%':>6} | {'MB/s':>6}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{str(r['name']):<26} | {int(r['vocab_size']):>7,} | "
            f"{float(r['fertility_syllable']):>9.4f} | {float(r['fertility_ws_word']):>8.4f} | "
            f"{float(r['compression_bytes_per_token']):>9.4f} | "
            f"{float(r['unk_rate_pct']):>7.4f} | {float(r['roundtrip_exact_pct']):>6.2f} | "
            f"{float(r['encode_mb_per_sec']):>6.2f}"
        )
    print("=" * len(header))


def main() -> None:
    parser = argparse.ArgumentParser(description="Part D.3 Vietnamese Tokenizer Benchmark")
    parser.add_argument("--input", type=Path, required=True, help="Path to 03_corpus_dedup.jsonl")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tokenizers"))
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[8000, 16000, 32000])
    parser.add_argument("--model-types", type=str, nargs="+", default=["bpe", "unigram"])
    parser.add_argument(
        "--train-max-bytes",
        type=int,
        default=150_000_000,
        help="Cap raw bytes sampled from train split for SentencePiece training (prevents RAM OOM)",
    )
    parser.add_argument("--input-sentence-size", type=int, default=500_000)
    parser.add_argument("--eval-docs", type=int, default=5000, help="Held-out test docs to benchmark")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--test-ratio", type=float, default=0.02)
    parser.add_argument(
        "--hf-baselines",
        type=str,
        nargs="*",
        default=["Qwen/Qwen2.5-0.5B"],
        help="HuggingFace multilingual tokenizer baselines for Part D.3 comparison",
    )
    parser.add_argument(
        "--scratch-bpe",
        type=Path,
        default=None,
        help="Optional saved JSON path from Part A.1 src/bpe.py to benchmark alongside SP",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Reuse already trained .model files")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sp_train_") as tmp_dir:
        train_txt = Path(tmp_dir) / "train_corpus.txt"
        print(f"[D.3] Streaming {args.input} to build disjoint train/test slices...")
        eval_docs, data_stats = prepare_sp_train_and_eval_data(
            jsonl_path=args.input,
            train_txt_path=train_txt,
            train_max_bytes=args.train_max_bytes,
            eval_docs_limit=args.eval_docs,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
        print(
            f"[D.3] Corpus stats: total_docs={data_stats['total_docs']:,} | "
            f"train_sample={data_stats['train_bytes_written'] / (1024*1024):.1f} MB "
            f"({data_stats['train_docs_used']:,} docs) | "
            f"heldout_eval={len(eval_docs):,} docs"
        )
        if not eval_docs:
            raise RuntimeError("No held-out eval documents found! Check input file or test_ratio.")

        results: List[Dict[str, object]] = []

        # 1) Train & evaluate 6 SentencePiece models (BPE & Unigram x 8k, 16k, 32k)
        for mtype in args.model_types:
            for vsize in args.vocab_sizes:
                tag = f"sp_{mtype}_{vsize // 1000}k"
                prefix = args.output_dir / tag
                model_path = Path(f"{prefix}.model")

                if args.skip_existing and model_path.exists():
                    print(f"[D.3] Reusing existing {model_path}")
                else:
                    print(f"[D.3] Training {tag} (type={mtype}, vocab={vsize})...")
                    t_s = time.perf_counter()
                    train_sentencepiece_model(
                        train_txt_path=train_txt,
                        model_prefix=prefix,
                        model_type=mtype,
                        vocab_size=vsize,
                        input_sentence_size=args.input_sentence_size,
                        num_threads=args.num_threads,
                    )
                    print(f"      Done in {time.perf_counter() - t_s:.1f}s -> {model_path}")

                sp = spm.SentencePieceProcessor(model_file=str(model_path))
                metrics = evaluate_tokenizer(
                    name=tag,
                    vocab_size=sp.get_piece_size(),
                    encode_fn=lambda s, _sp=sp: _sp.encode(s, out_type=int),
                    decode_fn=lambda ids, _sp=sp: _sp.decode(list(ids)),
                    unk_id=sp.unk_id(),
                    eval_docs=eval_docs,
                )
                results.append(metrics)

    # 2) Optional: Evaluate scratch Part A.1 ByteLevelBPE if provided
    if args.scratch_bpe is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bpe import ByteLevelBPE

        print(f"[D.3] Evaluating scratch A.1 ByteLevelBPE: {args.scratch_bpe}")
        bpe = ByteLevelBPE.load(args.scratch_bpe)
        results.append(
            evaluate_tokenizer(
                name=f"scratch_bpe_{bpe.vocab_size}",
                vocab_size=bpe.vocab_size,
                encode_fn=bpe.encode,
                decode_fn=bpe.decode,
                unk_id=None,
                eval_docs=eval_docs,
            )
        )

    # 3) Evaluate HuggingFace multilingual baseline(s) (allowed in Part D benchmarking)
    if args.hf_baselines:
        from transformers import AutoTokenizer

        for hf_name in args.hf_baselines:
            print(f"[D.3] Evaluating multilingual baseline: {hf_name}")
            hf_tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
            short_name = hf_name.split("/")[-1]
            results.append(
                evaluate_tokenizer(
                    name=f"hf_{short_name}",
                    vocab_size=len(hf_tok),
                    encode_fn=lambda s, _t=hf_tok: _t.encode(s, add_special_tokens=False),
                    decode_fn=lambda ids, _t=hf_tok: _t.decode(
                        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    ),
                    unk_id=hf_tok.unk_token_id,
                    eval_docs=eval_docs,
                )
            )

    print_summary_table(results)

    # Save JSON and CSV reports
    json_out = args.output_dir / "tokenizer_benchmark.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(
            {"data_stats": data_stats, "results": results},
            f,
            ensure_ascii=False,
            indent=2,
        )

    csv_out = args.output_dir / "tokenizer_benchmark.csv"
    fieldnames = [
        "name",
        "vocab_size",
        "fertility_syllable",
        "fertility_ws_word",
        "compression_bytes_per_token",
        "chars_per_token",
        "unk_rate_pct",
        "roundtrip_exact_pct",
        "encode_mb_per_sec",
        "total_tokens",
        "total_bytes",
    ]
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})

    print(f"[D.3] Saved reports -> {json_out} and {csv_out}")


if __name__ == "__main__":
    main()