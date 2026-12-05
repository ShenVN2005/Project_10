# Đề tài 10: Tiền huấn luyện mô hình ngôn ngữ tiếng Việt 5M–50M tham số

Đề tài cài đặt từ đầu một chuỗi tiền huấn luyện mô hình ngôn ngữ nhân quả tiếng Việt, gồm byte-level BPE, MinHash–LSH, CausalLM và bộ khớp định luật co giãn. Trên chuỗi này, nhóm:
- huấn luyện một họ mô hình 4.84M–49.04M tham số;
- khớp định luật Chinchilla và kiểm chứng ngoại suy 4× bằng một mô hình 196.24M huấn luyện độc lập;
- đo tác động của khử trùng lặp lên tổng quát hóa và hiện tượng ghi nhớ.

> **Lưu ý khi tải:**
> - Thư mục `project-10/` chứa mã nguồn, báo cáo (`report/`), tokenizer chính (`sp_unigram_16k.model`) và các file `eval_log.csv` — có thể chạy ngay `bash reproduce.sh checks fit plots` và `python demo.py --mode checks` mà không cần tải `Data/`.
> - Thư mục `Data/` chứa `project-10-data/` (ngữ liệu sau làm sạch `03_corpus_dedup.jsonl.zip` đã nén `.zip` để giảm dung lượng, dữ liệu mã hóa `.bin`, các biến thể tokenizer) và `project-10-runs/` (6 checkpoint `best.pt` chính `5m`, `12m`, `25m_dedup`, `25m_nondedup`, `50m`, `200m` đã lược bỏ trạng thái `optimizer` và lưu ở `fp16` để chạy trực tiếp `demo.py` và `eval_d5.py`).
> - Để chạy đánh giá D.5 hoặc demo sinh văn bản (`python demo.py --mode scale`, `python demo.py --mode ab`, `bash reproduce.sh eval`), sao chép/gộp nguyên hai thư mục `project-10-data/` và `project-10-runs/` từ `Data/` vào thư mục gốc của `project-10/` (giữ nguyên tên thư mục); chỉ cần giải nén `03_corpus_dedup.jsonl.zip` nếu muốn chạy lại bước `tokenizer` hoặc `encode` từ đầu.

## Cấu trúc thư mục

Cây thư mục mã nguồn và kết quả trên GitHub / thư mục `Code/` (dữ liệu và checkpoint nặng được tách sang thư mục `Data/` trên Google Drive ở mục [Dữ liệu và checkpoint](#dữ-liệu-và-checkpoint)):

```text
Project_10/
├── data_pipeline/                              # D.1–D.2: thu thập và làm sạch ngữ liệu
│   ├── d1_ingest.py
│   ├── d2_cleaner.py
│   └── run_pipeline_d1_d2.py                   # chạy D.1 -> D.2 -> A.2 MinHash–LSH
├── src/
│   ├── bpe.py                                  # A.1: byte-level BPE từ đầu
│   ├── minhash_lsh.py                          # A.2: MinHash–LSH (K=128, b=16, r=8)
│   ├── model.py                                # A.3: CausalLM (5m–200m)
│   ├── train.py                                # A.3: vòng huấn luyện
│   ├── scaling_law.py                          # A.4 & C.5: khớp Chinchilla + bootstrap
│   ├── tokenizer_bench.py                      # D.3: so sánh 6 SentencePiece và Qwen2.5
│   ├── tokenize_corpus.py                      # mã hóa uint16, tách 96/2/2 & khử nhiễm
│   ├── eval_d5.py                              # D.5: test BPB, cloze & ghi nhớ 50/50
│   └── plot_report.py                          # vẽ hình báo cáo
├── notebooks/
│   └── Project_10.ipynb                        # nhật ký chạy trên Colab
├── project-10-data/                            # dữ liệu & tokenizer (chi tiết ở mục Dữ liệu và checkpoint)
├── project-10-runs/                            # log & checkpoint các lượt chạy (chi tiết ở mục dưới)
├── report/
│   ├── figures/
│   │   ├── scaling_law_fit.{png,pdf}
│   │   └── d5_dedup_comparison.{png,pdf}
│   └── report_results/                         # JSON kết quả cho báo cáo
│       ├── meta.json                           # thống kê tập sau mã hóa
│       ├── scaling_law_{total,non_emb}.json
│       ├── extrapolation_200m_check.json       # đối chứng 200m với dự báo 4×
│       ├── reproducibility_5seeds.json         # mean ± std của 5m (seed 42–46)
│       ├── eval_d5_{5m,12m,25m_ab,50m,200m}.json
│       ├── vi_cloze.jsonl                      # 60 câu cloze tiếng Việt
│       ├── 5m_dedup_eval_log.csv
│       ├── 5m_dedup_seed43..46_eval_log.csv
│       └── 200m_dedup_eval_log.csv
├── demo.py                                     # demo kiểm chứng, sinh chữ & A/B
├── reproduce.sh
├── requirements.txt
└── README.md
```

## Dữ liệu và checkpoint

Trong `project-10-data/` và `project-10-runs/`, GitHub / thư mục `Code/` chỉ lưu các file nhẹ (`sp_unigram_16k.model`, bảng benchmark D.3 và `eval_log.csv`); toàn bộ dữ liệu lớn và checkpoint `.pt` nằm trong thư mục `Data/` trên Google Drive:

```text
Project_10/
├── project-10-data/
│   ├── 03_corpus_dedup.jsonl                   # dữ liệu sạch sau D.2 & khử trùng A.2 (~2.06 GB)
│   ├── 03_corpus_nondedup_d5.jsonl             # tập giữ trùng cho đối chứng A/B D.5 (~111 MB)
│   ├── 03_clusters_meta_d5.jsonl               # metadata cụm trùng MinHash–LSH
│   ├── tokenized/
│   │   └── sp_unigram_16k/                     # mảng uint16 đã mã hóa
│   │       ├── dedup_train.bin
│   │       ├── dedup_val.bin
│   │       ├── dedup_test.bin
│   │       └── nondedup_train.bin              # đã khử nhiễm val/test
│   └── tokenizers/
│       ├── sp_unigram_16k.model                # tokenizer chính đã chọn
│       ├── tokenizer_benchmark.{csv,json}      # bảng kết quả D.3
│       └── sp_{bpe,unigram}_{8k,16k,32k}.{model,vocab} # [Drive] toàn bộ biến thể
└── project-10-runs/
    └── {5m_dedup,5m_dedup_seed43..46,12m_dedup,25m_dedup,25m_nondedup,50m_dedup,200m_dedup}/
        ├── eval_log.csv                        # log kiểm định từng lượt chạy
        ├── best.pt                             # checkpoint val_loss thấp nhất
        └── latest.pt                           # checkpoint cuối cùng
```


## Môi trường

- Python ≥ 3.10.
- Cài thư viện:

  ```bash
  pip install -r requirements.txt
  ```

- Phần cứng đã dùng:
  - Năm lượt cơ sở (5m, 12m, 25m, 25m_nondedup, 50m) chạy trên NVIDIA L4, tổng 4.75 giờ GPU.
  - 200m_dedup và seed 43–46 chạy trên NVIDIA A100, tổng 1.84 giờ GPU.

## Kết quả chính

| Kết quả | Giá trị |
|---|---|
| Khớp Chinchilla (N_total, 48 điểm D ≥ 2M) | R² log = 0.9905; E = 1.998, α = 0.553, β = 0.401 |
| Giấu mô hình 50m khi khớp (LMO) | sai số tương đối trung bình 3.09% |
| Ngoại suy 4× (196M, 200M token) | dự báo 2.8720 [2.731; 3.064], thực tế 2.8225, lệch 1.75% |
| Tái lập 5 seed (5m, seed 42–46) | val_loss 4.2028 ± 0.0107, val_bpb 1.4190 ± 0.0036 |
| A/B khử trùng lặp (25m) | test BPB 1.0207 so với 1.2107; ghi nhớ 50/50 token 5.46% so với 46.64% |


## Tái lập

```bash
bash reproduce.sh                  # toàn bộ: dữ liệu → huấn luyện → khớp → đánh giá → hình
bash reproduce.sh checks fit plots # không cần GPU hay dữ liệu: kiểm chứng A, khớp C.5, vẽ hình
```

Các bước có thể chạy riêng:

| Bước | Nội dung | Điều kiện |
|---|---|---|
| `checks` | Kiểm chứng A.1–A.4 | CPU, khoảng 1 phút |
| `data` | D.1–D.2 | Có mạng, vài giờ CPU |
| `tokenizer` | D.3 | — |
| `encode` | Mã hóa uint16, tách tập | — |
| `train` | Huấn luyện | GPU, khoảng 6.6 giờ |
| `fit` | Khớp C.5 | — |
| `eval` | Đánh giá D.5 | Cần checkpoint |
| `plots` | Vẽ hình | — |

Bước `fit` chạy lại trên các `eval_log.csv` có sẵn cho cùng tham số với `report/report_results/scaling_law_total.json`, sai khác dưới 1e-6. Mọi bước dùng seed 42, trừ các lượt tái lập seed 43–46.

Hai file sau được tổng hợp trực tiếp từ các log trên, không qua script riêng:
- `reproducibility_5seeds.json`: trung bình ± độ lệch chuẩn (ddof = 1) của 5 lượt 5m.
- `extrapolation_200m_check.json`: so sánh log 200m với bảng ngoại suy trong `scaling_law_total.json`.

`notebooks/Project_10.ipynb` là nhật ký các lượt chạy trên Colab, không phải cách tái lập chuẩn:
- Một số ô đầu dùng đường dẫn cũ (`data/tokenized`, `artifacts/`), và khi đó thư mục `data_pipeline/` còn tên `data/`.
- Ô khớp scaling law dùng mẫu `*_dedup/eval_log.csv`. Mẫu này được chạy trước khi có `200m_dedup`. Nếu chạy lại bây giờ, nó sẽ lấy cả log 200m vào phép khớp, nên hãy dùng `bash reproduce.sh fit`, vốn liệt kê đúng 4 log.

## Demo

```bash
python demo.py --mode checks
python demo.py --mode scale --max-tokens 30
python demo.py --mode ab --max-tokens 30 --test-batches 40
```

Các chế độ `scale` và `ab` cần checkpoint `best.pt` trong `project-10-runs/`.

- Hoặc tạo lại toàn bộ dữ liệu và tokenizer bằng `bash reproduce.sh data tokenizer encode`.
- Nguồn dữ liệu và giấy phép:
  - `wikimedia/wikipedia` (`20231101.vi`, CC BY-SA 4.0).
  - `HuggingFaceFW/fineweb-2` (`vie_Latn`, ODC-BY 1.0).
- Datasheet và Model Card nằm trong báo cáo, Phần D.
