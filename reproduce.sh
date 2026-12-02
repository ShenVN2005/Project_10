#!/usr/bin/env bash
# Tai lap toan bo ket qua cua De tai 10, tu du lieu tho den bang va hinh trong bao cao.
#
# Cach dung:
#   bash reproduce.sh                 # chay tat ca cac buoc theo thu tu
#   bash reproduce.sh checks fit plots   # chi chay cac buoc duoc liet ke
#
# Cac buoc: checks data tokenizer encode train fit eval plots
#   checks    : kiem chung bat buoc Phan A (A.1-A.4), CPU, ~1 phut
#   data      : D.1-D.2 thu thap, lam sach, khu trung MinHash-LSH (can mang, vai gio CPU)
#   tokenizer : D.3 so sanh 6 bo SentencePiece + Qwen2.5-0.5B
#   encode    : ma hoa uint16 va tach tap 96/2/2 (seed 42)
#   train     : D.4 huan luyen 5m x 5 seed, 12m, 25m, 25m_nondedup, 50m, 200m (GPU, ~6.6 gio)
#   fit       : C.5 khop dinh luat Chinchilla (theo N_total va N_non_emb)
#   eval      : D.5 test BPB, cloze, ghi nho (can checkpoint tu buoc train)
#   plots     : ve lai hinh trong report/figures
#
# Ket qua da chay san nam trong report/report_results va project-10-runs/*/eval_log.csv,
# nen co the chay "checks fit plots" ma khong can GPU hay du lieu.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
DATA=project-10-data
TOK=$DATA/tokenized/sp_unigram_16k
RUNS=project-10-runs
RES=report/report_results
META=$TOK/meta.json

STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then
  STEPS=(checks data tokenizer encode train fit eval plots)
fi

step_checks() {
  echo "== [A] Kiem chung A.1-A.4"
  $PY src/bpe.py
  $PY src/minhash_lsh.py
  $PY src/model.py
  $PY src/scaling_law.py --sanity_check
}

step_data() {
  echo "== [D.1-D.2] Thu thap, lam sach, khu trung lap"
  $PY data/run_pipeline_d1_d2.py
  mkdir -p "$DATA"
  mv data/03_corpus_dedup.jsonl data/03_corpus_nondedup_d5.jsonl data/03_clusters_meta_d5.jsonl "$DATA"/
}

step_tokenizer() {
  echo "== [D.3] So sanh bo ma hoa"
  $PY src/tokenizer_bench.py --input "$DATA/03_corpus_dedup.jsonl" --output-dir "$DATA/tokenizers"
}

step_encode() {
  echo "== Ma hoa nhi phan va tach tap (stratified_hash 96/2/2, seed 42)"
  $PY src/tokenize_corpus.py \
    --tokenizer "$DATA/tokenizers/sp_unigram_16k.model" \
    --dedup-jsonl "$DATA/03_corpus_dedup.jsonl" \
    --nondedup-jsonl "$DATA/03_corpus_nondedup_d5.jsonl" \
    --output-dir "$TOK"
}

# train_one <ten_run> <model_size> <train_bin> <max_tokens> <micro_batch> <grad_accum> <max_lr> <num_log_evals> <seed>
train_one() {
  $PY src/train.py --model_size "$2" \
    --train_bin "$3" --val_bin "$TOK/dedup_val.bin" --meta_json "$META" \
    --out_dir "$RUNS/$1" --max_tokens "$4" \
    --micro_batch_size "$5" --grad_accum_steps "$6" --max_lr "$7" \
    --num_log_evals "$8" --seed "$9" --save_every_eval --resume
}

step_train() {
  echo "== [D.4] Huan luyen (65,536 token/buoc cho moi cau hinh)"
  local DED=$TOK/dedup_train.bin NON=$TOK/nondedup_train.bin
  train_one 5m_dedup        5m   "$DED" 50000000  16 8  1e-3 12 42
  for s in 43 44 45 46; do
    train_one "5m_dedup_seed$s" 5m "$DED" 50000000 32 4 1e-3 12 "$s"
  done
  train_one 12m_dedup       12m  "$DED" 100000000 16 8  1e-3 14 42
  train_one 25m_dedup       25m  "$DED" 150000000 8  16 6e-4 15 42
  train_one 25m_nondedup    25m  "$NON" 150000000 8  16 6e-4 15 42
  train_one 50m_dedup       50m  "$DED" 200000000 8  16 6e-4 15 42
  # Kiem chung ngoai suy 4x cho C.5 (khong dua vao phep khop)
  train_one 200m_dedup      200m "$DED" 200000000 8  16 3e-4 15 42
}

step_fit() {
  echo "== [C.5] Khop dinh luat Chinchilla tren 4 cau hinh dedup (seed 42)"
  local LOGS=("$RUNS/5m_dedup/eval_log.csv" "$RUNS/12m_dedup/eval_log.csv"
              "$RUNS/25m_dedup/eval_log.csv" "$RUNS/50m_dedup/eval_log.csv")
  $PY src/scaling_law.py --logs "${LOGS[@]}" --n_col n_params_total \
    --out_json "$RES/scaling_law_total.json"
  $PY src/scaling_law.py --logs "${LOGS[@]}" --n_col n_params_non_emb \
    --out_json "$RES/scaling_law_non_emb.json"
}

eval_one() {
  $PY src/eval_d5.py --ckpt_dedup "$RUNS/$1/best.pt" "${@:3}" \
    --meta_json "$META" --test_bin "$TOK/dedup_test.bin" \
    --sp_model "$DATA/tokenizers/sp_unigram_16k.model" \
    --cloze_jsonl "$RES/vi_cloze.jsonl" \
    --mem_source_bin "$TOK/nondedup_train.bin" --extract_duplicates \
    --n_mem_samples 500 --seed 42 --out_json "$RES/$2"
}

step_eval() {
  echo "== [D.5] Danh gia test BPB, cloze, ghi nho"
  eval_one 5m_dedup   eval_d5_5m.json
  eval_one 12m_dedup  eval_d5_12m.json
  eval_one 25m_dedup  eval_d5_25m_ab.json --ckpt_nondedup "$RUNS/25m_nondedup/best.pt"
  eval_one 50m_dedup  eval_d5_50m.json
  eval_one 200m_dedup eval_d5_200m.json
}

step_plots() {
  echo "== Ve lai hinh"
  $PY src/plot_report.py
}

for s in "${STEPS[@]}"; do
  case "$s" in
    checks|data|tokenizer|encode|train|fit|eval|plots) "step_$s" ;;
    *) echo "Buoc khong hop le: $s" >&2; exit 1 ;;
  esac
done
echo "Xong: ${STEPS[*]}"
