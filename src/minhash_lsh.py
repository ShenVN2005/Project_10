"""
a2_minhash_lsh.py - Pure Python/NumPy MinHash + Banding LSH (A.2) from scratch.
Features:
- Vectorized universal hashing (a*x + b) % p with p = 2^31 - 1 in uint64 (overflow-free)
- Deterministic 32-bit shingle hashing via stdlib zlib.crc32 (multiprocessing-safe)
- Chunked shingle hashing to bound per-worker RAM on ultra-long legal documents
- Disk-backed np.memmap signature matrix + band-by-band LSH + Union-Find clustering
- Exports both deduplicated corpus and non-deduplicated split for D.5 memorization
- Built-in mandatory sanity checks (Jaccard accuracy, variance == J(1-J)/K, optimal (b, r))
"""
import json
import math
import os
import random
import re
import tempfile
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# Mersenne prime p = 2^31 - 1.
# Since (p - 1)^2 + (p - 1) ~= 4.61e18 < 2^64 - 1 ~= 1.84e19,
# (a * x + b) % p is strictly overflow-free in uint64.
MERSENNE_PRIME = np.uint64((1 << 31) - 1)
_RE_TOKEN = re.compile(r"[a-zà-ỹ0-9]+", re.UNICODE)


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def extract_word_shingle_hashes(text: str, shingle_size: int = 5) -> np.ndarray:
    """
    Tokenize text into lowercase alphanumeric words, form word w-shingles,
    and deterministically hash each unique shingle into [0, p-1] using crc32.
    """
    tokens = _RE_TOKEN.findall(text.lower())
    n = len(tokens)
    if n == 0:
        return np.empty(0, dtype=np.uint64)

    p_int = int(MERSENNE_PRIME)
    if n < shingle_size:
        shingle_str = " ".join(tokens)
        h = zlib.crc32(shingle_str.encode("utf-8")) % p_int
        return np.array([h], dtype=np.uint64)

    # Deduplicate shingles first to reduce hashing work
    seen: Set[int] = set()
    for i in range(n - shingle_size + 1):
        shingle_bytes = " ".join(tokens[i : i + shingle_size]).encode("utf-8")
        seen.add(zlib.crc32(shingle_bytes) % p_int)
    return np.fromiter(seen, dtype=np.uint64, count=len(seen))


class MinHashVectorizer:
    """Pure NumPy vectorized MinHash using universal hashing h_i(x) = (a_i * x + b_i) % p."""

    def __init__(self, num_perm: int = 128, seed: int = 42, shingle_block_size: int = 4096):
        self.num_perm = num_perm
        self.seed = seed
        self.shingle_block_size = shingle_block_size
        rng = np.random.default_rng(seed)
        p_int = int(MERSENNE_PRIME)
        # a in [1, p-1], b in [0, p-1]
        self.a = rng.integers(1, p_int, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, p_int, size=num_perm, dtype=np.uint64)

    def signature_from_hashes(self, shingle_hashes: np.ndarray) -> np.ndarray:
        """Compute K-dim uint32 MinHash signature from 1D uint64 shingle hashes."""
        if shingle_hashes.size == 0:
            return np.full(self.num_perm, np.uint32(MERSENNE_PRIME), dtype=np.uint32)

        sig = np.full(self.num_perm, MERSENNE_PRIME, dtype=np.uint64)
        a_row = self.a[None, :]  # (1, K)
        b_row = self.b[None, :]  # (1, K)
        bs = self.shingle_block_size

        # Process in blocks so ultra-long documents never spike RAM
        for start in range(0, shingle_hashes.size, bs):
            x_col = shingle_hashes[start : start + bs, None]  # (B, 1)
            hashed = (x_col * a_row + b_row) % MERSENNE_PRIME  # (B, K) uint64, no overflow
            block_min = hashed.min(axis=0)
            np.minimum(sig, block_min, out=sig)

        return sig.astype(np.uint32)

    def signature_from_text(self, text: str, shingle_size: int = 5) -> np.ndarray:
        hashes = extract_word_shingle_hashes(text, shingle_size=shingle_size)
        return self.signature_from_hashes(hashes)

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(sig_a == sig_b))


# --- Worker globals for multiprocessing without pickling large state repeatedly ---
_WORKER_MH: Optional[MinHashVectorizer] = None
_WORKER_SHINGLE_SIZE: int = 5


def _init_worker(num_perm: int, seed: int, shingle_size: int) -> None:
    global _WORKER_MH, _WORKER_SHINGLE_SIZE
    _WORKER_MH = MinHashVectorizer(num_perm=num_perm, seed=seed)
    _WORKER_SHINGLE_SIZE = shingle_size


def _worker_batch_signatures(texts: List[str]) -> np.ndarray:
    assert _WORKER_MH is not None
    out = np.empty((len(texts), _WORKER_MH.num_perm), dtype=np.uint32)
    for i, txt in enumerate(texts):
        out[i] = _WORKER_MH.signature_from_text(txt, shingle_size=_WORKER_SHINGLE_SIZE)
    return out


class UnionFind:
    """Iterative Disjoint Set Union with path compression and union by rank."""

    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[x] != root:
            nxt = int(self.parent[x])
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def compute_optimal_br(num_perm: int = 128, threshold: float = 0.8) -> List[Dict[str, float]]:
    """
    Analyze candidate (b, r) banding configurations with b * r <= num_perm.
    Computes inflection threshold t* = (1/b)^(1/r) and S-curve probabilities.
    """
    candidates = []
    for r in range(2, num_perm + 1):
        b = num_perm // r
        if b < 2:
            continue
        t_star = (1.0 / b) ** (1.0 / r)
        p_05 = 1.0 - (1.0 - 0.5 ** r) ** b
        p_07 = 1.0 - (1.0 - 0.7 ** r) ** b
        p_t = 1.0 - (1.0 - threshold ** r) ** b
        p_09 = 1.0 - (1.0 - 0.9 ** r) ** b
        candidates.append({
            "b": b,
            "r": r,
            "used_k": b * r,
            "t_star": t_star,
            "p_at_0.5": p_05,
            "p_at_0.7": p_07,
            "p_at_threshold": p_t,
            "p_at_0.9": p_09,
            "dist_to_threshold": abs(t_star - threshold),
        })
    candidates.sort(key=lambda d: d["dist_to_threshold"])
    return candidates


def _count_jsonl_lines(path: str) -> int:
    count = 0
    with open(path, "rb") as f:
        for _ in f:
            count += 1
    return count


def _iter_text_batches(path: str, batch_size: int) -> Iterable[List[str]]:
    batch: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            batch.append(rec.get("text", ""))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def deduplicate_corpus_lsh(
    input_jsonl: str,
    output_dedup_jsonl: str,
    output_nondedup_d5_jsonl: str,
    output_clusters_meta_jsonl: str,
    num_perm: int = 128,
    num_bands: int = 16,
    rows_per_band: int = 8,
    jaccard_threshold: float = 0.8,
    shingle_size: int = 5,
    batch_size: int = 1000,
    num_workers: Optional[int] = None,
    nondedup_d5_max_bytes: int = 150 * 1024 * 1024,
    seed: int = 42,
    memmap_dir: Optional[str] = None,
) -> Dict:
    """
    Scalable 2-stage MinHash-LSH deduplication for >= 1GB corpora:
      Pass 1: Parallel MinHash signature extraction -> disk-backed np.memmap (N, K) uint32
      LSH:    Band-by-band bucketing + Union-Find with exact signature Jaccard >= threshold
      Pass 2: Stream input JSONL once to write:
              - corpus_dedup.jsonl (1 canonical document per cluster)
              - corpus_nondedup_d5.jsonl (duplicate-preserving split for D.5 memorization)
              - duplicate_clusters_d5.jsonl (cluster_id & multiplicity metadata)
    """
    assert num_bands * rows_per_band <= num_perm, "b * r must be <= K"
    set_all_seeds(seed)
    num_workers = num_workers or max(1, (os.cpu_count() or 2) - 1)

    n_docs = _count_jsonl_lines(input_jsonl)
    if n_docs == 0:
        raise ValueError(f"Empty input file: {input_jsonl}")

    tmp_dir = memmap_dir or tempfile.mkdtemp(prefix="minhash_memmap_")
    os.makedirs(tmp_dir, exist_ok=True)
    sig_path = os.path.join(tmp_dir, "signatures.memmap")

    # --- Pass 1: Compute MinHash signatures into memmap ---
    sigs = np.memmap(sig_path, dtype=np.uint32, mode="w+", shape=(n_docs, num_perm))
    offset = 0
    if num_workers == 1:
        mh = MinHashVectorizer(num_perm=num_perm, seed=seed)
        for batch in _iter_text_batches(input_jsonl, batch_size):
            for i, txt in enumerate(batch):
                sigs[offset + i] = mh.signature_from_text(txt, shingle_size=shingle_size)
            offset += len(batch)
    else:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(num_perm, seed, shingle_size),
        ) as ex:
            for sig_batch in ex.map(_worker_batch_signatures, _iter_text_batches(input_jsonl, batch_size)):
                bsz = sig_batch.shape[0]
                sigs[offset : offset + bsz] = sig_batch
                offset += bsz
    sigs.flush()

    # --- Stage 2: Band-by-band LSH + Signature Jaccard Verification ---
    uf = UnionFind(n_docs)
    candidate_checks = 0
    verified_merges = 0
    min_matches = int(math.ceil(jaccard_threshold * num_perm))

    for band_idx in range(num_bands):
        col_start = band_idx * rows_per_band
        col_end = col_start + rows_per_band

        # Load only current band slice into RAM: (N, r) uint32 -> ~32 MB for 1M docs, r=8
        band_slice = np.ascontiguousarray(sigs[:, col_start:col_end])
        buckets: Dict[bytes, List[int]] = defaultdict(list)

        for doc_idx in range(n_docs):
            key = band_slice[doc_idx].tobytes()
            buckets[key].append(doc_idx)

        del band_slice  # free RAM immediately before verification

        # Verify collisions within each bucket using cluster leaders (avoids O(m^2) blowup)
        for doc_list in buckets.values():
            if len(doc_list) < 2:
                continue
            leaders: List[int] = [doc_list[0]]
            leader_sigs: List[np.ndarray] = [sigs[doc_list[0]]]

            for doc_id in doc_list[1:]:
                root_d = uf.find(doc_id)
                matched_any = False
                cur_sig = sigs[doc_id]
                for ldr_id, ldr_sig in zip(leaders, leader_sigs):
                    if root_d == uf.find(ldr_id):
                        matched_any = True
                        break
                    candidate_checks += 1
                    # Exact MinHash Jaccard check on full K-length signature
                    if int(np.count_nonzero(cur_sig == ldr_sig)) >= min_matches:
                        uf.union(doc_id, ldr_id)
                        verified_merges += 1
                        matched_any = True
                        break
                if not matched_any and len(leaders) < 64:
                    leaders.append(doc_id)
                    leader_sigs.append(cur_sig)

        buckets.clear()

    # Release memmap handle
    del sigs
    try:
        os.remove(sig_path)
    except OSError:
        pass

    # --- Compute cluster memberships ---
    clusters: Dict[int, List[int]] = defaultdict(list)
    for doc_idx in range(n_docs):
        clusters[uf.find(doc_idx)].append(doc_idx)

    # Canonical doc to keep per cluster (lowest index)
    keep_indices: Set[int] = {members[0] for members in clusters.values()}

    # Build D.5 non-deduplicated split:
    # Include ALL duplicate clusters (size >= 2) plus a random sample of singletons
    # up to nondedup_d5_max_bytes so D.5 can contrast k=1 vs k>=2 memorization cleanly.
    dup_clusters = [c for c in clusters.values() if len(c) >= 2]
    singleton_clusters = [c for c in clusters.values() if len(c) == 1]
    rng = random.Random(seed)
    rng.shuffle(dup_clusters)
    rng.shuffle(singleton_clusters)

    # Pre-select doc indices prioritized for D.5 (duplicates first, then singletons)
    doc_to_cluster_info: Dict[int, Tuple[int, int]] = {}
    for cid, members in clusters.items():
        csize = len(members)
        for m in members:
            doc_to_cluster_info[m] = (cid, csize)

    # Target ~50% bytes from duplicate clusters and ~50% from singletons inside D.5 split
    d5_dup_indices: Set[int] = {m for c in dup_clusters for m in c}
    d5_singleton_order: Set[int] = {c[0] for c in singleton_clusters}

    # --- Pass 2: Stream input JSONL to write outputs ---
    for p in (output_dedup_jsonl, output_nondedup_d5_jsonl, output_clusters_meta_jsonl):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)

    dedup_bytes = 0
    dedup_docs = 0
    d5_dup_bytes = 0
    d5_single_bytes = 0
    d5_docs = 0
    d5_dup_cap = nondedup_d5_max_bytes // 2
    d5_single_cap = nondedup_d5_max_bytes - d5_dup_cap

    with open(input_jsonl, "r", encoding="utf-8") as fin, \
         open(output_dedup_jsonl, "w", encoding="utf-8") as f_dedup, \
         open(output_nondedup_d5_jsonl, "w", encoding="utf-8") as f_d5, \
         open(output_clusters_meta_jsonl, "w", encoding="utf-8") as f_meta:
        for idx, line in enumerate(fin):
            rec = json.loads(line)
            b_len = len(rec.get("text", "").encode("utf-8"))
            cid, csize = doc_to_cluster_info[idx]

            if idx in keep_indices:
                rec_dedup = dict(rec)
                rec_dedup["cluster_id"] = int(cid)
                f_dedup.write(json.dumps(rec_dedup, ensure_ascii=False) + "\n")
                dedup_bytes += b_len
                dedup_docs += 1

            # Write to D.5 non-dedup split (preserving exact duplicate occurrences)
            write_d5 = False
            if idx in d5_dup_indices and d5_dup_bytes < d5_dup_cap:
                write_d5 = True
                d5_dup_bytes += b_len
            elif idx in d5_singleton_order and d5_single_bytes < d5_single_cap:
                write_d5 = True
                d5_single_bytes += b_len

            if write_d5:
                rec_d5 = dict(rec)
                rec_d5["cluster_id"] = int(cid)
                rec_d5["cluster_size"] = int(csize)
                f_d5.write(json.dumps(rec_d5, ensure_ascii=False) + "\n")
                f_meta.write(
                    json.dumps(
                        {
                            "doc_id": rec.get("doc_id", str(idx)),
                            "cluster_id": int(cid),
                            "cluster_size": int(csize),
                            "is_canonical": idx in keep_indices,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                d5_docs += 1

    return {
        "input_docs": n_docs,
        "dedup_docs": dedup_docs,
        "removed_docs": n_docs - dedup_docs,
        "dedup_rate_pct": round(100.0 * (n_docs - dedup_docs) / n_docs, 2),
        "dedup_mb": round(dedup_bytes / (1024 * 1024), 2),
        "num_duplicate_clusters": len(dup_clusters),
        "d5_nondedup_docs": d5_docs,
        "d5_nondedup_mb": round((d5_dup_bytes + d5_single_bytes) / (1024 * 1024), 2),
        "candidate_checks": candidate_checks,
        "verified_merges": verified_merges,
        "params": {
            "K": num_perm,
            "b": num_bands,
            "r": rows_per_band,
            "threshold": jaccard_threshold,
            "shingle_size": shingle_size,
        },
    }


# =============================================================================
# MANDATORY VERIFICATION & SANITY CHECKS (Part A.2 & C.4)
# =============================================================================
def run_mandatory_sanity_checks(
    K: int = 128,
    n_trials: int = 400,
    target_threshold: float = 0.8,
) -> None:
    print("=" * 72)
    print(f"SANITY CHECK 1: MinHash Jaccard Unbiasedness & Variance J(1-J)/K (K={K})")
    print("=" * 72)
    set_all_seeds(2025)

    # Construct synthetic shingle sets with EXACT known Jaccard J
    # Using union size U = 1000 so J = |A cap B| / |A cup B| is exact to 3 decimals.
    union_size = 1000
    target_jaccards = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]
    rng = np.random.default_rng(2025)
    p_int = int(MERSENNE_PRIME)

    # Generate distinct deterministic shingle hash pool in [0, p-1]
    universe = rng.choice(p_int, size=union_size, replace=False).astype(np.uint64)

    print(
        f"{'Exact J':>8} | {'Mean J_hat':>10} | {'Abs Bias':>9} | "
        f"{'Emp Var':>10} | {'Theo Var':>10} | {'Var Ratio':>9}"
    )
    print("-" * 72)

    for j_exact in target_jaccards:
        inter_size = int(round(j_exact * union_size))
        rem = union_size - inter_size
        only_a = rem // 2
        # A = [0 : inter + only_a], B = [0 : inter] U [inter + only_a : union_size]
        set_a = universe[: inter_size + only_a]
        set_b = np.concatenate([universe[:inter_size], universe[inter_size + only_a :]])

        # Double-check exact Jaccard
        exact_check = len(set(set_a.tolist()) & set(set_b.tolist())) / len(
            set(set_a.tolist()) | set(set_b.tolist())
        )
        assert abs(exact_check - j_exact) < 1e-9

        # Run n_trials independent MinHash initializations to measure empirical mean & variance
        estimates = np.empty(n_trials, dtype=np.float64)
        for t in range(n_trials):
            mh = MinHashVectorizer(num_perm=K, seed=10_000 + t)
            sig_a = mh.signature_from_hashes(set_a)
            sig_b = mh.signature_from_hashes(set_b)
            estimates[t] = MinHashVectorizer.estimate_jaccard(sig_a, sig_b)

        mean_est = float(np.mean(estimates))
        abs_bias = abs(mean_est - j_exact)
        emp_var = float(np.var(estimates, ddof=1))
        theo_var = j_exact * (1.0 - j_exact) / K
        var_ratio = emp_var / theo_var

        print(
            f"{j_exact:8.2f} | {mean_est:10.5f} | {abs_bias:9.5f} | "
            f"{emp_var:10.6f} | {theo_var:10.6f} | {var_ratio:9.3f}"
        )

        # Assertions: unbiasedness within 4 standard errors of the trial mean,
        # and empirical variance within reasonable chi-square sampling band [0.75, 1.25]
        se_of_mean = math.sqrt(theo_var / n_trials)
        assert abs_bias < 4.0 * se_of_mean, f"Bias too large at J={j_exact}: {abs_bias}"
        assert 0.75 <= var_ratio <= 1.25, f"Variance mismatch at J={j_exact}: ratio={var_ratio:.3f}"

    print("\n" + "=" * 72)
    print(f"SANITY CHECK 2: Optimal (b, r) for K={K}, target threshold={target_threshold}")
    print("=" * 72)
    br_table = compute_optimal_br(num_perm=K, threshold=target_threshold)
    print(
        f"{'(b, r)':>10} | {'b*r':>4} | {'t*=(1/b)^(1/r)':>14} | "
        f"{'P(0.5)':>8} | {'P(0.7)':>8} | {'P(0.8)':>8} | {'P(0.9)':>8}"
    )
    print("-" * 72)
    for row in br_table[:6]:
        print(
            f"{str((row['b'], row['r'])):>10} | {row['used_k']:4d} | {row['t_star']:14.4f} | "
            f"{row['p_at_0.5']:8.4f} | {row['p_at_0.7']:8.4f} | "
            f"{row['p_at_threshold']:8.4f} | {row['p_at_0.9']:8.4f}"
        )

    print("\n" + "=" * 72)
    print("SANITY CHECK 3: End-to-End LSH Deduplication + D.5 Non-Dedup Split")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "sample_clean.jsonl")
        dedup_path = os.path.join(tmp, "corpus_dedup.jsonl")
        d5_path = os.path.join(tmp, "corpus_nondedup_d5.jsonl")
        meta_path = os.path.join(tmp, "clusters_meta_d5.jsonl")

        base_vi = (
            "Mô hình ngôn ngữ lớn được huấn luyện trước trên tập dữ liệu văn bản tiếng Việt "
            "quy mô lớn giúp cải thiện đáng kể hiệu năng trên nhiều tác vụ xử lý ngôn ngữ tự nhiên "
            "bao gồm tóm tắt văn bản, hỏi đáp kiến thức và phân loại ngữ nghĩa chuyên sâu."
        )
        # Doc 0, 1, 2: near-duplicates (Jaccard > 0.85)
        # Doc 3: completely distinct topic
        docs = [
            {"doc_id": "d0", "text": base_vi, "source": "test", "license": "CC0", "url": "", "crawl_date": "2025-01-01"},
            {"doc_id": "d1", "text": base_vi + " Đây là bản sao gần trùng thứ nhất.", "source": "test", "license": "CC0", "url": "", "crawl_date": "2025-01-01"},
            {"doc_id": "d2", "text": base_vi + " Đây là bản sao gần trùng thứ hai.", "source": "test", "license": "CC0", "url": "", "crawl_date": "2025-01-01"},
            {
                "doc_id": "d3",
                "text": (
                    "Luật Doanh nghiệp quy định về việc thành lập, tổ chức quản lý, tổ chức lại, "
                    "giải thể và hoạt động có liên quan của doanh nghiệp bao gồm công ty trách nhiệm hữu hạn, "
                    "công ty cổ phần, công ty hợp danh và doanh nghiệp tư nhân tại Việt Nam."
                ),
                "source": "test",
                "license": "Public-Domain",
                "url": "",
                "crawl_date": "2025-01-01",
            },
        ]
        with open(in_path, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        stats = deduplicate_corpus_lsh(
            input_jsonl=in_path,
            output_dedup_jsonl=dedup_path,
            output_nondedup_d5_jsonl=d5_path,
            output_clusters_meta_jsonl=meta_path,
            num_perm=128,
            num_bands=16,
            rows_per_band=8,
            jaccard_threshold=0.8,
            shingle_size=5,
            num_workers=1,
            memmap_dir=tmp,
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        assert stats["dedup_docs"] == 2, f"Expected 2 unique docs, got {stats['dedup_docs']}"
        assert stats["num_duplicate_clusters"] == 1
        assert stats["d5_nondedup_docs"] == 4, "D.5 split should preserve duplicates + singletons"

    print("\nALL MANDATORY A.2 MINHASH-LSH SANITY CHECKS PASSED!")


if __name__ == "__main__":
    run_mandatory_sanity_checks(K=128, n_trials=400, target_threshold=0.8)