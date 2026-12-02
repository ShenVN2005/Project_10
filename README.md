# Đề tài 10: Tiền huấn luyện mô hình ngôn ngữ tiếng Việt 5M–50M tham số

Đề tài cài đặt từ đầu một chuỗi tiền huấn luyện mô hình ngôn ngữ nhân quả tiếng Việt, gồm byte-level BPE, MinHash–LSH, CausalLM và bộ khớp định luật co giãn. Trên chuỗi này, nhóm:
- huấn luyện một họ mô hình 4.84M–49.04M tham số;
- khớp định luật Chinchilla và kiểm chứng ngoại suy 4× bằng một mô hình 196.24M huấn luyện độc lập;
- đo tác động của khử trùng lặp lên tổng quát hóa và hiện tượng ghi nhớ.

## Kết quả chính

| Kết quả | Giá trị |
|---|---|
| Khớp Chinchilla (N_total, 48 điểm D ≥ 2M) | R² log = 0.9905; E = 1.998, α = 0.553, β = 0.401 |
| Giấu mô hình 50m khi khớp (LMO) | sai số tương đối trung bình 3.09% |
| Ngoại suy 4× (196M, 200M token) | dự báo 2.8720 [2.731; 3.064], thực tế 2.8225, lệch 1.75% |
| Tái lập 5 seed (5m, seed 42–46) | val_loss 4.2028 ± 0.0107, val_bpb 1.4190 ± 0.0036 |
| A/B khử trùng lặp (25m) | test BPB 1.0207 so với 1.2107; ghi nhớ 50/50 token 5.46% so với 46.64% |

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `src/bpe.py` | A.1: byte-level BPE từ đầu |
| `src/minhash_lsh.py` | A.2: MinHash–LSH khử trùng lặp |
| `src/model.py` | A.3: CausalLM (RMSNorm, RoPE, SwiGLU) và cấu hình 5m–200m |
| `src/train.py` | A.3: vòng huấn luyện (AMP, tích lũy gradient, warmup–cosine, cắt gradient) |
| `src/scaling_law.py` | A.4 và C.5: khớp Chinchilla bằng Huber, multi-start, bootstrap |
| `data/` | D.1–D.2: thu thập (Wikipedia, FineWeb-2), làm sạch, gọi khử trùng |
| `src/tokenizer_bench.py` | D.3: so sánh 6 bộ SentencePiece và Qwen2.5-0.5B |
| `src/tokenize_corpus.py` | Mã hóa uint16, tách tập 96/2/2 (seed 42) |
| `src/eval_d5.py` | D.5: test BPB, cloze tiếng Việt, kiểm tra ghi nhớ |
| `src/plot_report.py` | Vẽ hình trong `report/figures` |
| `demo.py` | Demo: kiểm chứng trực tiếp, sinh văn bản, so sánh A/B |
| `notebooks/Project_10.ipynb` | Nhật ký chạy thực tế trên Google Colab, giữ nguyên output |
| `project-10-runs/*/eval_log.csv` | Log kiểm định của mọi lượt huấn luyện |
| `report/report_results/` | JSON kết quả khớp, đánh giá D.5, tái lập 5 seed, kiểm chứng 200m |

## Môi trường

- Python ≥ 3.10.
- Cài thư viện:

  ```bash
  pip install -r requirements.txt
  ```

- Phần cứng đã dùng:
  - Năm lượt cơ sở (5m, 12m, 25m, 25m_nondedup, 50m) chạy trên NVIDIA L4, tổng 4.75 giờ GPU.
  - 200m_dedup và seed 43–46 chạy trên NVIDIA A100, tổng 1.84 giờ GPU.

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
- Một số ô đầu dùng đường dẫn cũ (`data/tokenized`, `artifacts/`).
- Ô khớp scaling law dùng mẫu `*_dedup/eval_log.csv`. Mẫu này được chạy trước khi có `200m_dedup`. Nếu chạy lại bây giờ, nó sẽ lấy cả log 200m vào phép khớp, nên hãy dùng `bash reproduce.sh fit`, vốn liệt kê đúng 4 log.

## Demo

```bash
python demo.py --mode checks
python demo.py --mode scale --max-tokens 30
python demo.py --mode ab --max-tokens 30 --test-batches 40
```

Các chế độ `scale` và `ab` cần checkpoint `best.pt` trong `project-10-runs/`.

## Dữ liệu và checkpoint

Kho ngữ liệu đã xử lý (khoảng 2.1 GB), các file `.bin` và checkpoint `.pt` không đưa lên Git vì vượt giới hạn dung lượng.
- Tạo lại toàn bộ dữ liệu bằng `bash reproduce.sh data tokenizer encode`.
- Nguồn dữ liệu và giấy phép:
  - `wikimedia/wikipedia` (`20231101.vi`, CC BY-SA 4.0).
  - `HuggingFaceFW/fineweb-2` (`vie_Latn`, ODC-BY 1.0).
- Datasheet và Model Card nằm trong báo cáo, Phần D.
