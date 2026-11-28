"""Part A.1: Byte-level BPE implemented strictly from scratch (pure Python/NumPy).

No external tokenization libraries (tokenizers, tiktoken, sentencepiece) are used.
Implements:
  - Exact non-overlapping pair counting (handling self-pair overlaps like [a, a, a]).
  - Efficient merge table learning via chunk frequency table + inverted index + max-heap
    with lazy deletion.
  - Lossless pre-tokenization partitioning all Unicode code points (preserving NFC/NFD).
  - Cached encode(), byte-table decode(), JSON save/load.
  - Built-in mandatory sanity checks:
      1) 100% decode(encode(s)) == s across Vietnamese NFC/NFD, punctuation, whitespace, emojis.
      2) Exact B.2 merge length reduction invariant at every merge step.
      3) Throughput benchmark on a multi-MB synthetic Vietnamese corpus.
"""

from __future__ import annotations

import heapq
import json
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


# ASCII punctuation characters explicitly separated while keeping all non-ASCII
# characters (including Vietnamese NFC letters, NFD combining marks Mn, and emojis)
# intact within word chunks.
_ASCII_PUNCT = r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""
_ESC_PUNCT = re.escape(_ASCII_PUNCT)
# Partition of all Unicode code points:
#   Branch 1: optional leading ASCII space + maximal run of non-whitespace, non-ASCII-punct
#   Branch 2: optional leading ASCII space + maximal run of ASCII-punct
#   Branch 3: maximal run of whitespace
# Since {whitespace} U {ASCII punct} U {everything else} = all Unicode chars,
# "".join(DEFAULT_PATTERN.findall(s)) == s holds for EVERY Python string s.
DEFAULT_PRETOKEN_PATTERN = (
    r" ?[^\s" + _ESC_PUNCT + r"]+| ?[" + _ESC_PUNCT + r"]+|\s+"
)


def _count_non_overlapping_pairs(seq: Sequence[int]) -> Dict[Tuple[int, int], int]:
    """Count exact non-overlapping greedy left-to-right occurrences of every pair in O(n).

    For u != v, occurrences cannot overlap.
    For u == v, a maximal run of length r contributes floor(r / 2).
    """
    counts: Dict[Tuple[int, int], int] = {}
    n = len(seq)
    if n < 2:
        return counts

    prev_self_consumed = False
    for i in range(n - 1):
        a = seq[i]
        b = seq[i + 1]
        if a == b:
            if prev_self_consumed:
                prev_self_consumed = False
                continue
            prev_self_consumed = True
        else:
            prev_self_consumed = False
        pair = (a, b)
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge_seq_once(
    seq: Sequence[int], pair: Tuple[int, int], new_id: int
) -> Tuple[Tuple[int, ...], int]:
    """Replace all non-overlapping left-to-right occurrences of `pair` with `new_id`."""
    p0, p1 = pair
    out: List[int] = []
    n = len(seq)
    i = 0
    merges = 0
    while i < n:
        if i < n - 1 and seq[i] == p0 and seq[i + 1] == p1:
            out.append(new_id)
            i += 2
            merges += 1
        else:
            out.append(seq[i])
            i += 1
    return tuple(out), merges


@dataclass
class MergeStepRecord:
    """Diagnostic record for verifying the B.2 length reduction theorem."""
    step: int
    pair: Tuple[int, int]
    new_id: int
    expected_non_overlap_count: int
    actual_length_reduction: int
    corpus_len_before: int
    corpus_len_after: int


class ByteLevelBPE:
    """From-scratch Byte-level Byte Pair Encoding tokenizer."""

    def __init__(
        self,
        pretokenize: bool = True,
        pattern: str = DEFAULT_PRETOKEN_PATTERN,
        special_tokens: Optional[Dict[str, int]] = None,
    ) -> None:
        self.pretokenize = pretokenize
        self.pattern_str = pattern
        self._compiled_pattern = re.compile(pattern)

        # Base byte vocabulary: 0..255
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Ordered list of merges: [(a, b, new_id), ...]
        self.merges: List[Tuple[int, int, int]] = []
        # Fast lookup: (a, b) -> (merge_rank, new_id)
        self.merge_ranks: Dict[Tuple[int, int], Tuple[int, int]] = {}
        # Optional special tokens mapped to IDs >= len(base + merges)
        self.special_tokens: Dict[str, int] = dict(special_tokens or {})
        self.inv_special_tokens: Dict[int, str] = {
            v: k for k, v in self.special_tokens.items()
        }
        self._encode_cache: Dict[bytes, Tuple[int, ...]] = {}
        self.merge_history: List[MergeStepRecord] = []

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def _split_text(self, text: str) -> List[str]:
        if not text:
            return []
        if not self.pretokenize:
            return [text]
        return self._compiled_pattern.findall(text)

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int,
        min_pair_freq: int = 2,
        special_tokens: Optional[Sequence[str]] = None,
        record_history: bool = False,
        verbose: bool = False,
    ) -> "ByteLevelBPE":
        """Learn BPE merge table up to `vocab_size` (excluding special tokens if passed)."""
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256 for byte-level BPE, got {vocab_size}")

        num_special = len(special_tokens) if special_tokens else 0
        target_merges = vocab_size - 256 - num_special
        if target_merges < 0:
            raise ValueError(
                f"vocab_size ({vocab_size}) too small for 256 bytes + {num_special} special tokens"
            )

        # Reset state
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self.merge_ranks = {}
        self.special_tokens = {}
        self.inv_special_tokens = {}
        self._encode_cache.clear()
        self.merge_history = []

        # Step 1: Build unique chunk frequency table
        chunk_counter: Counter[bytes] = Counter()
        for doc in texts:
            if not doc:
                continue
            for chunk in self._split_text(doc):
                chunk_counter[chunk.encode("utf-8")] += 1

        # Unique sequences and their corpus multiplicities
        words: List[Tuple[int, ...]] = []
        word_freqs: List[int] = []
        total_corpus_len = 0
        for raw_bytes, freq in chunk_counter.items():
            seq = tuple(raw_bytes)
            words.append(seq)
            word_freqs.append(freq)
            total_corpus_len += len(seq) * freq

        # Step 2: Initialize exact non-overlapping pair counts & inverted index
        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

        for wid, (seq, freq) in enumerate(zip(words, word_freqs)):
            if len(seq) < 2:
                continue
            local_counts = _count_non_overlapping_pairs(seq)
            for pair, cnt in local_counts.items():
                pair_counts[pair] += cnt * freq
                pair_to_words[pair].add(wid)

        # Max-heap via negated counts; deterministic tie-break on smallest pair tuple
        heap: List[Tuple[int, Tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_pair_freq
        ]
        heapq.heapify(heap)

        t0 = time.perf_counter()
        # Step 3: Iterative greedy merges
        for step in range(target_merges):
            best_pair: Optional[Tuple[int, int]] = None
            best_count = 0

            # Pop highest-count valid pair using lazy deletion
            while heap:
                neg_cnt, pair = heapq.heappop(heap)
                cnt = -neg_cnt
                cur_cnt = pair_counts.get(pair, 0)
                if cur_cnt == cnt and cur_cnt >= min_pair_freq:
                    best_pair = pair
                    best_count = cnt
                    break

            if best_pair is None:
                break

            new_id = 256 + step
            p0, p1 = best_pair
            self.vocab[new_id] = self.vocab[p0] + self.vocab[p1]
            self.merges.append((p0, p1, new_id))
            self.merge_ranks[best_pair] = (step, new_id)

            len_before = total_corpus_len
            affected_wids = list(pair_to_words.pop(best_pair, ()))
            actual_reduction = 0
            modified_pairs: Set[Tuple[int, int]] = set()

            for wid in affected_wids:
                seq = words[wid]
                freq = word_freqs[wid]
                old_local = _count_non_overlapping_pairs(seq)
                if best_pair not in old_local:
                    continue

                new_seq, n_merges = _merge_seq_once(seq, best_pair, new_id)
                words[wid] = new_seq
                actual_reduction += n_merges * freq

                new_local = _count_non_overlapping_pairs(new_seq)
                all_pairs = old_local.keys() | new_local.keys()
                for p in all_pairs:
                    old_c = old_local.get(p, 0)
                    new_c = new_local.get(p, 0)
                    if old_c != new_c:
                        delta = (new_c - old_c) * freq
                        updated = pair_counts.get(p, 0) + delta
                        if updated <= 0:
                            pair_counts.pop(p, None)
                        else:
                            pair_counts[p] = updated
                            modified_pairs.add(p)

                    if new_c > 0 and old_c == 0:
                        pair_to_words[p].add(wid)
                    elif new_c == 0 and old_c > 0:
                        wset = pair_to_words.get(p)
                        if wset is not None:
                            wset.discard(wid)
                            if not wset:
                                pair_to_words.pop(p, None)

            # Push updated pair counts onto heap
            for p in modified_pairs:
                c = pair_counts.get(p, 0)
                if c >= min_pair_freq:
                    heapq.heappush(heap, (-c, p))

            total_corpus_len -= actual_reduction

            # Strict internal invariant (Theorem B.2):
            # Each merge reduces total corpus token length by exact non-overlapping count.
            if actual_reduction != best_count:
                raise RuntimeError(
                    f"B.2 invariant violated at step {step} for pair {best_pair}: "
                    f"expected reduction={best_count}, actual={actual_reduction}"
                )
            if pair_counts.get(best_pair, 0) != 0:
                raise RuntimeError(
                    f"Stale count remaining for merged pair {best_pair}: {pair_counts[best_pair]}"
                )

            if record_history:
                self.merge_history.append(
                    MergeStepRecord(
                        step=step,
                        pair=best_pair,
                        new_id=new_id,
                        expected_non_overlap_count=best_count,
                        actual_length_reduction=actual_reduction,
                        corpus_len_before=len_before,
                        corpus_len_after=total_corpus_len,
                    )
                )

            if verbose and ((step + 1) % 500 == 0 or step == target_merges - 1):
                elapsed = time.perf_counter() - t0
                print(
                    f"[BPE] step {step + 1:5d}/{target_merges} | "
                    f"pair={best_pair} -> {new_id} | count={best_count:,} | "
                    f"corpus_tokens={total_corpus_len:,} | {elapsed:.2f}s"
                )

        # Register optional special tokens after learned merges
        if special_tokens:
            next_id = 256 + len(self.merges)
            for tok in special_tokens:
                if tok in self.special_tokens:
                    continue
                self.special_tokens[tok] = next_id
                self.inv_special_tokens[next_id] = tok
                next_id += 1

        return self

    def _encode_bytes(self, raw: bytes) -> Tuple[int, ...]:
        """Encode a single UTF-8 byte chunk using learned merge ranks."""
        cached = self._encode_cache.get(raw)
        if cached is not None:
            return cached

        ids = list(raw)
        if len(ids) < 2 or not self.merge_ranks:
            res = tuple(ids)
            if len(self._encode_cache) < 200_000:
                self._encode_cache[raw] = res
            return res

        merge_ranks = self.merge_ranks
        while len(ids) >= 2:
            best_rank = 1 << 60
            best_pair: Optional[Tuple[int, int]] = None
            best_new_id = -1

            # Find lowest-rank (earliest learned) mergeable pair in current sequence
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = merge_ranks.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank, best_new_id = info
                    best_pair = pair

            if best_pair is None:
                break

            # Merge all non-overlapping left-to-right occurrences of best_pair
            p0, p1 = best_pair
            new_ids: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
                    new_ids.append(best_new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        res = tuple(ids)
        if len(self._encode_cache) < 200_000:
            self._encode_cache[raw] = res
        return res

    def encode(self, text: str, allow_special: bool = False) -> List[int]:
        """Encode a string into token IDs (guaranteed lossless on all valid UTF-8 strings)."""
        if not text:
            return []

        if allow_special and self.special_tokens:
            special_re = re.compile(
                "(" + "|".join(re.escape(k) for k in self.special_tokens) + ")"
            )
            parts = special_re.split(text)
            out: List[int] = []
            for part in parts:
                if not part:
                    continue
                if part in self.special_tokens:
                    out.append(self.special_tokens[part])
                else:
                    for chunk in self._split_text(part):
                        out.extend(self._encode_bytes(chunk.encode("utf-8")))
            return out

        out = []
        for chunk in self._split_text(text):
            out.extend(self._encode_bytes(chunk.encode("utf-8")))
        return out

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into a UTF-8 string."""
        if not token_ids:
            return ""

        byte_parts: List[bytes] = []
        for tid in token_ids:
            tid_int = int(tid)
            if tid_int in self.vocab:
                byte_parts.append(self.vocab[tid_int])
            elif tid_int in self.inv_special_tokens:
                if not skip_special_tokens:
                    byte_parts.append(self.inv_special_tokens[tid_int].encode("utf-8"))
            else:
                raise ValueError(f"Unknown token ID: {tid_int}")
        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """Serialize BPE vocabulary and merge table to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "pretokenize": self.pretokenize,
            "pattern": self.pattern_str,
            "vocab_size": self.vocab_size,
            "merges": [[a, b, new_id] for a, b, new_id in self.merges],
            "special_tokens": self.special_tokens,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ByteLevelBPE":
        """Load a saved ByteLevelBPE tokenizer from JSON."""
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        tok = cls(
            pretokenize=bool(payload["pretokenize"]),
            pattern=payload["pattern"],
            special_tokens=payload.get("special_tokens", {}),
        )
        for rank, (a, b, new_id) in enumerate(payload["merges"]):
            a, b, new_id = int(a), int(b), int(new_id)
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
            tok.merges.append((a, b, new_id))
            tok.merge_ranks[(a, b)] = (rank, new_id)
        return tok


# ---------------------------------------------------------------------------
# Mandatory A.1 Sanity Checks & B.2 Merge Length Reduction Verification
# ---------------------------------------------------------------------------

def _bruteforce_non_overlapping_count(
    seqs: Sequence[Tuple[int, ...]], pair: Tuple[int, int]
) -> int:
    """Independent brute-force reference scanner to verify Theorem B.2."""
    p0, p1 = pair
    total = 0
    for seq in seqs:
        i = 0
        n = len(seq)
        while i < n - 1:
            if seq[i] == p0 and seq[i + 1] == p1:
                total += 1
                i += 2
            else:
                i += 1
    return total


def run_sanity_checks() -> None:
    """Run all mandatory A.1 & B.2 verification tests."""
    random.seed(42)
    np.random.seed(42)

    print("=== [A.1 Sanity Check 1] B.2 Exact Merge Length Reduction (Overlapping Edge Cases) ===")
    # Deliberately include self-pair runs (aaaaa, bbbbbb) and alternating runs (abababa)
    b2_corpus = [
        "aaaaa bbbbbb ccccccc abababa",
        "Tiếng Việt: hòa hoà thủy thuỷ Nguyễn Văn Ánh — 2025! 🇻🇳",
        unicodedata.normalize("NFD", "Tiếng Việt NFD: hòa thủy Nguyễn Văn Ánh"),
        "aaaa\n\n\t\t    ....!!!!????",
    ] * 5

    for pretok in (False, True):
        bpe = ByteLevelBPE(pretokenize=pretok)
        bpe.train(b2_corpus, vocab_size=340, min_pair_freq=2, record_history=True)
        assert len(bpe.merge_history) > 20, "Expected at least 20 merges on B.2 test corpus"

        # Independent replay from scratch to cross-check every single step against brute-force scanner
        if pretok:
            replay_seqs: List[Tuple[int, ...]] = [
                tuple(chunk.encode("utf-8"))
                for doc in b2_corpus
                for chunk in bpe._split_text(doc)
            ]
        else:
            replay_seqs = [tuple(doc.encode("utf-8")) for doc in b2_corpus]

        for rec in bpe.merge_history:
            ref_len_before = sum(len(s) for s in replay_seqs)
            ref_non_overlap = _bruteforce_non_overlapping_count(replay_seqs, rec.pair)

            # Apply merge on reference replay
            replay_seqs = [_merge_seq_once(s, rec.pair, rec.new_id)[0] for s in replay_seqs]
            ref_len_after = sum(len(s) for s in replay_seqs)

            assert ref_len_before == rec.corpus_len_before
            assert ref_len_after == rec.corpus_len_after
            assert ref_non_overlap == rec.expected_non_overlap_count
            assert (ref_len_before - ref_len_after) == ref_non_overlap == rec.actual_length_reduction

        print(
            f"  [PASS] pretokenize={str(pretok):5s}: verified {len(bpe.merge_history)} merges; "
            f"L_0={bpe.merge_history[0].corpus_len_before} -> "
            f"L_final={bpe.merge_history[-1].corpus_len_after} (exact match with B.2)."
        )

    print("\n=== [A.1 Sanity Check 2] 100% Lossless Round-trip decode(encode(s)) == s ===")
    vi_nfc = (
        "Trăm năm trong cõi người ta, chữ tài chữ mệnh khéo là ghét nhau. "
        "Tiếng Việt có đầy đủ dấu thanh: à á ả ã ạ, ă ằ ắ ẳ ẵ ặ, â ầ ấ ẩ ẫ ậ, "
        "đ, ê ề ế ể ễ ệ, ô ồ ố ổ ỗ ộ, ơ ờ ớ ở ỡ ợ, ư ừ ứ ử ữ ự, ỳ ý ỷ ỹ ỵ. "
        "Quy tắc bỏ dấu cũ/mới: hòa/hoà, thủy/thuỷ, quý/quý, tỏa/toả."
    )
    vi_nfd = unicodedata.normalize("NFD", vi_nfc)
    mixed_nfc_nfd = vi_nfc[:80] + " | " + vi_nfd[80:160] + " | " + vi_nfc[160:]

    train_corpus = [vi_nfc, vi_nfd, mixed_nfc_nfd, "Hello, world! 12345 😀🇻🇳👨‍👩‍👧‍👦"] * 20
    bpe = ByteLevelBPE(pretokenize=True)
    bpe.train(
        train_corpus,
        vocab_size=600,
        min_pair_freq=2,
        special_tokens=["<|endoftext|>", "<|pad|>"],
    )

    test_strings = [
        "",
        " ",
        "     ",
        "\n",
        "\t\r\n  \n\t",
        "a",
        "aaaaa",
        "Tiếng Việt",
        vi_nfc,
        vi_nfd,
        mixed_nfc_nfd,
        # Tone & combining diacritic edge cases
        "oà òa uý úy hoà hòa thuỷ thủy",
        unicodedata.normalize("NFD", "oà òa uý úy hoà hòa thuỷ thủy"),
        # Punctuation, quotes, symbols, code
        """!@#$%^&*()_+-=[]{}|;':",./<>?`~ «» — … “tiếng Việt” ‘nháy đơn’""",
        '{"text": "Hà Nội — TP.HCM\\nGiá: 1.500.000₫ (100%)", "url": "https://vn.example/a?x=1&y=2"}',
        "def f(x): return x ** 2  # chú thích tiếng Việt\n",
        # Emojis: simple, skin tone, ZWJ family, regional flag, keycap
        "😀😂🥹🔥🚀",
        "👍 👍🏻 👍🏽 👍🏿",
        "👨‍👩‍👧‍👦 👩‍💻 🏳️‍🌈 🇻🇳 🇯🇵 1️⃣",
        "Mix: Sài Gòn 🇻🇳 trời mưa 🌧️, uống cà phê ☕ sữa đá! 👨‍👩‍👧‍👦",
        # Non-ASCII whitespace (NBSP, ideographic space, zero-width space)
        "A\u00a0B\u200bC\u3000D",
        # Literal special token text when allow_special=False must still round-trip verbatim
        "Raw text containing <|endoftext|> literally.",
        # Unseen scripts (CJK, Arabic, Cyrillic, Greek, Math)
        "日本語 中文 한국어 العربية Русский Ελληνικά ∑∫√∞≈≠≤≥",
    ]

    # Save & reload test
    tmp_path = Path("/tmp/test_a1_bpe_vocab.json")
    bpe.save(tmp_path)
    bpe_loaded = ByteLevelBPE.load(tmp_path)
    tmp_path.unlink(missing_ok=True)

    passed = 0
    for idx, s in enumerate(test_strings):
        ids_orig = bpe.encode(s)
        ids_load = bpe_loaded.encode(s)
        assert ids_orig == ids_load, f"Save/load mismatch on test {idx}: {s!r}"
        decoded = bpe_loaded.decode(ids_load)
        assert decoded == s, (
            f"Round-trip failed on test {idx}:\n"
            f"  original: {s!r}\n"
            f"  decoded : {decoded!r}"
        )
        passed += 1

    # Also verify allow_special=True behavior
    special_ids = bpe_loaded.encode("Xin chào<|endoftext|>", allow_special=True)
    assert special_ids[-1] == bpe_loaded.special_tokens["<|endoftext|>"]
    assert bpe_loaded.decode(special_ids, skip_special_tokens=True) == "Xin chào"

    print(
        f"  [PASS] {passed}/{len(test_strings)} (100%) strings passed exact decode(encode(s)) == s "
        f"and save/load consistency (vocab_size={bpe_loaded.vocab_size})."
    )

    print("\n=== [A.1 Sanity Check 3] Multi-MB Training & Encoding Speed Check ===")
    # Build ~2 MB synthetic Vietnamese corpus
    base_sentences = [
        "Mô hình ngôn ngữ lớn được huấn luyện trước trên tập dữ liệu văn bản tiếng Việt quy mô lớn.",
        "Thuật toán Byte-level BPE giải quyết triệt để vấn đề từ ngoài từ vựng bằng bảng mã UTF-8.",
        "Định luật tỷ lệ Chinchilla chỉ ra sự cân bằng tối ưu giữa số lượng tham số và số lượng token.",
        "Hà Nội, Đà Nẵng và Thành phố Hồ Chí Minh là những trung tâm kinh tế, khoa học hàng đầu Việt Nam.",
        "Quá trình khử trùng lặp bằng MinHash-LSH giúp giảm thiểu hiện tượng ghi nhớ và cải thiện chất lượng dữ liệu.",
    ]
    rng = random.Random(42)
    synth_docs = [
        " ".join(rng.choices(base_sentences, k=8)) + f" (mẫu {i}).\n"
        for i in range(1800)
    ]
    total_mb = sum(len(d.encode("utf-8")) for d in synth_docs) / (1024 * 1024)

    t0 = time.perf_counter()
    fast_bpe = ByteLevelBPE(pretokenize=True)
    fast_bpe.train(synth_docs, vocab_size=1500, min_pair_freq=2, verbose=False)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    total_tokens = sum(len(fast_bpe.encode(d)) for d in synth_docs)
    t_enc = time.perf_counter() - t1
    cr = (total_mb * 1024 * 1024) / total_tokens

    print(
        f"  [PASS] Trained vocab=1500 on {total_mb:.2f} MB in {t_train:.2f}s | "
        f"Encoded {total_mb:.2f} MB -> {total_tokens:,} tokens in {t_enc:.2f}s "
        f"({total_mb / max(t_enc, 1e-6):.2f} MB/s, {cr:.2f} bytes/token)."
    )


if __name__ == "__main__":
    run_sanity_checks()