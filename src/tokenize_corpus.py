"""Fast parallel corpus tokenizer -> np.memmap uint16 .bin files for Parts D.4 & D.5.

Features:
  - Supports both SentencePiece (.model) and scratch Part A.1 ByteLevelBPE (.json).
  - Splits 03_corpus_dedup.jsonl into train/val/test without leakage:
      * `stratified_hash` (default): deterministic document-hash split stratified across
        all sources (preserves in-distribution scaling law evaluation).
      * `holdout_source`: holds out entire specified sources for val/test.
  - Automatically decontaminates 03_corpus_nondedup_d5.jsonl against all dedup val/test
    document hashes so Part D.5 evaluation on shared val/test has zero leakage.
  - Streams uint16 token arrays directly to disk (constant RAM), then verifies every .bin
    file by reopening via np.memmap and decoding a sample slice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


# Global worker state initialized once per worker process
_WORKER_TOKENIZER: Any = None
_WORKER_EOS_ID: int = 2
_WORKER_KIND: str = "sp"


def _normalize_doc_hash(text: str) -> bytes:
    """16-byte canonical blake2b hash for split assignment & D.5 decontamination."""
    norm = unicodedata.normalize("NFC", text).strip()
    norm = re.sub(r"\s+", " ", norm)
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()


def _assign_split(
    text: str,
    source: str,
    strategy: str,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    val_sources: Set[str],
    test_sources: Set[str],
) -> Tuple[str, bytes]:
    doc_hash = _normalize_doc_hash(text)
    if strategy == "holdout_source":
        if source in test_sources:
            return "test", doc_hash
        if source in val_sources:
            return "val", doc_hash
        return "train", doc_hash

    # Stratified deterministic hash split (same rule as src/tokenizer_bench.py)
    h = hashlib.blake2b(
        doc_hash,
        digest_size=8,
        person=f"split{seed:06d}".encode("ascii")[:16],
    ).digest()
    bucket = int.from_bytes(h, "little") / float(1 << 64)
    if bucket < test_ratio:
        return "test", doc_hash
    if bucket < test_ratio + val_ratio:
        return "val", doc_hash
    return "train", doc_hash


def _init_worker(tokenizer_path: str, eos_id: int) -> None:
    global _WORKER_TOKENIZER, _WORKER_EOS_ID, _WORKER_KIND
    _WORKER_EOS_ID = eos_id
    p = Path(tokenizer_path)
    if p.suffix == ".model":
        import sentencepiece as spm

        _WORKER_TOKENIZER = spm.SentencePieceProcessor(model_file=str(p))
        _WORKER_KIND = "sp"
    elif p.suffix == ".json":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bpe import ByteLevelBPE

        _WORKER_TOKENIZER = ByteLevelBPE.load(p)
        _WORKER_KIND = "bpe"
    else:
        raise ValueError(f"Unsupported tokenizer file: {tokenizer_path}")


def _encode_batch_worker(texts: List[str]) -> Tuple[bytes, int, int]:
    """Encode a batch of documents into contiguous uint16 bytes with trailing EOS per doc."""
    all_ids: List[int] = []
    total_utf8_bytes = 0
    eos_id = _WORKER_EOS_ID

    if _WORKER_KIND == "sp":
        sp = _WORKER_TOKENIZER
        for text in texts:
            total_utf8_bytes += len(text.encode("utf-8"))
            ids = sp.encode(text, out_type=int)
            all_ids.extend(ids)
            all_ids.append(eos_id)
    else:
        bpe = _WORKER_TOKENIZER
        for text in texts:
            total_utf8_bytes += len(text.encode("utf-8"))
            ids = bpe.encode(text)
            all_ids.extend(ids)
            all_ids.append(eos_id)

    arr = np.asarray(all_ids, dtype=np.uint16)
    return arr.tobytes(), len(arr), total_utf8_bytes


def _load_tokenizer_meta(tokenizer_path: Path) -> Tuple[int, int, int, int]:
    """Return (vocab_size, bos_id, eos_id, pad_id) and enforce uint16 safety."""
    if tokenizer_path.suffix == ".model":
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        vocab_size = sp.get_piece_size()
        bos_id = sp.bos_id()
        eos_id = sp.eos_id()
        pad_id = sp.pad_id()
    elif tokenizer_path.suffix == ".json":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bpe import ByteLevelBPE

        bpe = ByteLevelBPE.load(tokenizer_path)
        vocab_size = bpe.vocab_size
        eos_id = bpe.special_tokens.get("<|endoftext|>", vocab_size)
        if eos_id == vocab_size:
            vocab_size += 1
        bos_id = -1
        pad_id = bpe.special_tokens.get("<|pad|>", -1)
    else:
        raise ValueError(f"Unsupported tokenizer file: {tokenizer_path}")

    if vocab_size > 65535:
        raise ValueError(
            f"vocab_size={vocab_size} exceeds uint16 max (65535). Use a smaller vocab or uint32."
        )
    if eos_id < 0 or eos_id >= vocab_size:
        raise ValueError(f"Invalid eos_id={eos_id} for vocab_size={vocab_size}")
    return vocab_size, bos_id, eos_id, pad_id


def _iter_jsonl_docs(path: Path) -> Iterable[Tuple[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            if not text or not text.strip():
                continue
            source = str(obj.get("source", "unknown"))
            yield source, text


def verify_memmap_bin(
    bin_path: Path,
    expected_tokens: int,
    vocab_size: int,
    tokenizer_path: Path,
) -> None:
    """Mandatory post-write verification using np.memmap."""
    if expected_tokens == 0:
        print(f"  [WARN] {bin_path.name} has 0 tokens.")
        return

    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    assert len(mm) == expected_tokens, (
        f"Length mismatch for {bin_path}: memmap={len(mm)} vs expected={expected_tokens}"
    )
    max_id = int(mm.max())
    assert max_id < vocab_size, f"Token ID out of range in {bin_path}: max={max_id} >= {vocab_size}"

    # Decode first 64 tokens as visual UTF-8 sanity check
    sample_ids = mm[:64].astype(int).tolist()
    if tokenizer_path.suffix == ".model":
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        preview = sp.decode(sample_ids)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bpe import ByteLevelBPE

        preview = ByteLevelBPE.load(tokenizer_path).decode(sample_ids)

    preview_clean = preview.replace("\n", "\\n")[:120]
    print(
        f"  [VERIFY PASS] {bin_path.name}: {len(mm):,} uint16 tokens "
        f"({bin_path.stat().st_size / (1024*1024):.2f} MB) | max_id={max_id} | "
        f"preview='{preview_clean}...'"
    )
    del mm


def tokenize_dedup_splits(
    jsonl_path: Path,
    output_dir: Path,
    tokenizer_path: Path,
    eos_id: int,
    strategy: str,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    val_sources: Set[str],
    test_sources: Set[str],
    workers: int,
    batch_docs: int,
) -> Tuple[Dict[str, Any], Set[bytes]]:
    """Stream-tokenize 03_corpus_dedup.jsonl into dedup_{train,val,test}.bin."""
    splits = ("train", "val", "test")
    bin_paths = {s: output_dir / f"dedup_{s}.bin" for s in splits}
    files = {s: bin_paths[s].open("wb") for s in splits}
    buffers: Dict[str, List[str]] = {s: [] for s in splits}

    split_stats: Dict[str, Dict[str, Any]] = {
        s: {
            "bin_file": bin_paths[s].name,
            "docs": 0,
            "tokens": 0,
            "utf8_bytes": 0,
            "source_docs": Counter(),
        }
        for s in splits
    }
    eval_doc_hashes: Set[bytes] = set()

    t0 = time.perf_counter()
    with mp.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(str(tokenizer_path), eos_id),
    ) as pool:
        pending: List[Tuple[str, mp.pool.ApplyResult]] = []

        def flush_split(s: str) -> None:
            if not buffers[s]:
                return
            batch = buffers[s]
            buffers[s] = []
            pending.append((s, pool.apply_async(_encode_batch_worker, (batch,))))

        def drain_completed(wait_all: bool = False) -> None:
            nonlocal pending
            keep: List[Tuple[str, mp.pool.ApplyResult]] = []
            for s, res in pending:
                if wait_all or res.ready():
                    raw_bytes, n_toks, n_utf8 = res.get()
                    files[s].write(raw_bytes)
                    split_stats[s]["tokens"] += n_toks
                    split_stats[s]["utf8_bytes"] += n_utf8
                else:
                    keep.append((s, res))
            pending = keep

        for source, text in _iter_jsonl_docs(jsonl_path):
            s, doc_hash = _assign_split(
                text=text,
                source=source,
                strategy=strategy,
                seed=seed,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                val_sources=val_sources,
                test_sources=test_sources,
            )
            if s in ("val", "test"):
                eval_doc_hashes.add(doc_hash)

            split_stats[s]["docs"] += 1
            split_stats[s]["source_docs"][source] += 1
            buffers[s].append(text)

            if len(buffers[s]) >= batch_docs:
                flush_split(s)
                # Bound queued tasks in RAM to 2 * workers
                while len(pending) >= workers * 2:
                    drain_completed(wait_all=False)
                    if len(pending) >= workers * 2:
                        time.sleep(0.01)

        for s in splits:
            flush_split(s)
        drain_completed(wait_all=True)

    for f in files.values():
        f.close()

    elapsed = time.perf_counter() - t0
    for s in splits:
        st = split_stats[s]
        st["bytes_per_token"] = round(st["utf8_bytes"] / max(st["tokens"], 1), 6)
        st["source_docs"] = dict(st["source_docs"])
        print(
            f"[DEDUP {s:5s}] docs={st['docs']:,} | tokens={st['tokens']:,} | "
            f"bytes/tok={st['bytes_per_token']:.4f} | sources={st['source_docs']}"
        )
    print(f"[DEDUP] Completed in {elapsed:.1f}s (tracked {len(eval_doc_hashes):,} eval hashes).")
    return split_stats, eval_doc_hashes


def tokenize_nondedup_train(
    jsonl_path: Path,
    output_dir: Path,
    tokenizer_path: Path,
    eos_id: int,
    eval_doc_hashes: Set[bytes],
    workers: int,
    batch_docs: int,
) -> Dict[str, Any]:
    """Tokenize 03_corpus_nondedup_d5.jsonl -> nondedup_train.bin with val/test decontamination."""
    bin_path = output_dir / "nondedup_train.bin"
    stats: Dict[str, Any] = {
        "bin_file": bin_path.name,
        "docs_kept": 0,
        "docs_decontaminated_dropped": 0,
        "tokens": 0,
        "utf8_bytes": 0,
        "source_docs": Counter(),
    }

    t0 = time.perf_counter()
    with bin_path.open("wb") as fout, mp.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(str(tokenizer_path), eos_id),
    ) as pool:
        buf: List[str] = []
        pending: List[mp.pool.ApplyResult] = []

        def drain(wait_all: bool = False) -> None:
            nonlocal pending
            keep = []
            for res in pending:
                if wait_all or res.ready():
                    raw_bytes, n_toks, n_utf8 = res.get()
                    fout.write(raw_bytes)
                    stats["tokens"] += n_toks
                    stats["utf8_bytes"] += n_utf8
                else:
                    keep.append(res)
            pending = keep

        for source, text in _iter_jsonl_docs(jsonl_path):
            doc_hash = _normalize_doc_hash(text)
            if doc_hash in eval_doc_hashes:
                stats["docs_decontaminated_dropped"] += 1
                continue

            stats["docs_kept"] += 1
            stats["source_docs"][source] += 1
            buf.append(text)
            if len(buf) >= batch_docs:
                pending.append(pool.apply_async(_encode_batch_worker, (buf,)))
                buf = []
                while len(pending) >= workers * 2:
                    drain(wait_all=False)
                    if len(pending) >= workers * 2:
                        time.sleep(0.01)

        if buf:
            pending.append(pool.apply_async(_encode_batch_worker, (buf,)))
        drain(wait_all=True)

    elapsed = time.perf_counter() - t0
    stats["bytes_per_token"] = round(stats["utf8_bytes"] / max(stats["tokens"], 1), 6)
    stats["source_docs"] = dict(stats["source_docs"])
    print(
        f"[NONDEDUP train] kept={stats['docs_kept']:,} | "
        f"decontaminated_dropped={stats['docs_decontaminated_dropped']:,} | "
        f"tokens={stats['tokens']:,} | bytes/tok={stats['bytes_per_token']:.4f} | "
        f"time={elapsed:.1f}s"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tokenize dedup & non-dedup JSONL corpora into np.memmap uint16 .bin files."
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to SentencePiece .model or scratch A.1 BPE .json",
    )
    parser.add_argument("--dedup-jsonl", type=Path, required=True, help="Path to 03_corpus_dedup.jsonl")
    parser.add_argument(
        "--nondedup-jsonl",
        type=Path,
        default=None,
        help="Optional path to 03_corpus_nondedup_d5.jsonl for Part D.5",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split-strategy",
        choices=["stratified_hash", "holdout_source"],
        default="stratified_hash",
    )
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--test-ratio", type=float, default=0.02)
    parser.add_argument("--val-sources", type=str, nargs="*", default=[])
    parser.add_argument("--test-sources", type=str, nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--batch-docs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.split_strategy == "holdout_source" and not (args.val_sources or args.test_sources):
        raise ValueError("--split-strategy holdout_source requires --val-sources and/or --test-sources")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab_size, bos_id, eos_id, pad_id = _load_tokenizer_meta(args.tokenizer)
    print(
        f"[INIT] tokenizer={args.tokenizer} | vocab_size={vocab_size:,} | "
        f"bos={bos_id}, eos={eos_id}, pad={pad_id} | dtype=uint16 | workers={args.workers}"
    )

    dedup_stats, eval_hashes = tokenize_dedup_splits(
        jsonl_path=args.dedup_jsonl,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        eos_id=eos_id,
        strategy=args.split_strategy,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        val_sources=set(args.val_sources),
        test_sources=set(args.test_sources),
        workers=args.workers,
        batch_docs=args.batch_docs,
    )

    nondedup_stats = None
    if args.nondedup_jsonl is not None:
        nondedup_stats = tokenize_nondedup_train(
            jsonl_path=args.nondedup_jsonl,
            output_dir=args.output_dir,
            tokenizer_path=args.tokenizer,
            eos_id=eos_id,
            eval_doc_hashes=eval_hashes,
            workers=args.workers,
            batch_docs=args.batch_docs,
        )

    print("\n=== Post-write np.memmap Verification ===")
    for s in ("train", "val", "test"):
        verify_memmap_bin(
            bin_path=args.output_dir / f"dedup_{s}.bin",
            expected_tokens=dedup_stats[s]["tokens"],
            vocab_size=vocab_size,
            tokenizer_path=args.tokenizer,
        )
    if nondedup_stats is not None:
        verify_memmap_bin(
            bin_path=args.output_dir / "nondedup_train.bin",
            expected_tokens=nondedup_stats["tokens"],
            vocab_size=vocab_size,
            tokenizer_path=args.tokenizer,
        )

    meta = {
        "tokenizer": str(args.tokenizer),
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "split_strategy": args.split_strategy,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "dedup": dedup_stats,
        "nondedup_d5": nondedup_stats,
    }
    meta_path = args.output_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Saved dataset metadata -> {meta_path}")


if __name__ == "__main__":
    main()