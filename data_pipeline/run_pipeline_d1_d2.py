# run_pipeline_d1_d2.py
import os
import sys; sys.path.append(".")
import json
from d1_ingest import build_raw_corpus
from d2_cleaner import clean_jsonl_corpus, CleaningConfig
from src.minhash_lsh import deduplicate_corpus_lsh

DATA_DIR = os.environ.get("DATA_DIR", "project-10-data")
os.makedirs(DATA_DIR, exist_ok=True)

# 1. D.1: Tải ~1.5GB raw text với đầy đủ metadata cho Datasheet
ingest_stats = build_raw_corpus(
    output_path=os.path.join(DATA_DIR, "01_raw_corpus.jsonl"),
    fineweb_target_mb=550,
    # legal_jsonl_path=os.path.join(DATA_DIR, "vbpl_legal.jsonl"),       # Bổ sung nếu đã dump sẵn
    # wikisource_jsonl_path=os.path.join(DATA_DIR, "viwikisource.jsonl"),
)
print("D.1 Ingest:", json.dumps(ingest_stats, indent=2, ensure_ascii=False))

# 2. D.2: Làm sạch (NFC, dấu thanh, PII, lọc chất lượng)
clean_stats = clean_jsonl_corpus(
    input_path=os.path.join(DATA_DIR, "01_raw_corpus.jsonl"),
    output_path=os.path.join(DATA_DIR, "02_clean_corpus.jsonl"),
    cfg=CleaningConfig(),
)
print("D.2 Clean:", json.dumps(clean_stats, indent=2, ensure_ascii=False))

# 3. A.2: MinHash-LSH khử trùng & tách tập non-dedup cho thí nghiệm D.5
dedup_stats = deduplicate_corpus_lsh(
    input_jsonl=os.path.join(DATA_DIR, "02_clean_corpus.jsonl"),
    output_dedup_jsonl=os.path.join(DATA_DIR, "03_corpus_dedup.jsonl"),
    output_nondedup_d5_jsonl=os.path.join(DATA_DIR, "03_corpus_nondedup_d5.jsonl"),
    output_clusters_meta_jsonl=os.path.join(DATA_DIR, "03_clusters_meta_d5.jsonl"),
    num_perm=128,
    num_bands=16,          # 2-stage LSH: Recall ~94.7% ở J=0.8 + exact sig verify >= 0.8
    rows_per_band=8,
    jaccard_threshold=0.8,
    shingle_size=5,
    batch_size=2000,
    num_workers=4,         # Điều chỉnh theo số CPU cores của Colab/Kaggle
    nondedup_d5_max_bytes=150 * 1024 * 1024,  # 150MB phân tập giữ trùng cho D.5
    seed=42,
)
print("A.2 Dedup:", json.dumps(dedup_stats, indent=2, ensure_ascii=False))