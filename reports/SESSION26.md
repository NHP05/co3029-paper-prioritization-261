# Session 26 · Last Dance 4

Chọn **A_unified_nested**, giữ 331/596. [CSV](../submissions/submission.csv) và [bản khóa](../submissions/archive/session26_ld4_final.csv) có SHA-256 `35d77e9c26e4c797feaad62da866f89cb36aaa0ca7a313553c9b36af785a18e8`. Chưa có điểm Kaggle LD4.

## Xác minh nguồn

Ba tệp lịch sử đều được tái tạo đúng từng byte, Spearman 1 và không đổi tập giữ. S21 Primary dùng α = 0,50 theo mã băm đã kiểm chứng. S16H dùng đúng Hedge. Dữ liệu S21 được tái tạo từ cache bằng [mã phục hồi](../src/session26/recover.py). Chỉ dùng CPU, không có mô hình sinh, API, SPECTER2 hoặc SciBERT trong phép trộn.

| Nguồn | SHA-256 |
| --- | --- |
| S23 | 2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17 |
| S16H | 91d20d8051e3213c9149c6ba1b3026ae1baed47da8b2f5aa83c5bac923f26681 |
| S21P | 47991280a125770406985b0eaea396127b8d4179afd7ea28a4d5c97032b58ab6 |

| Cặp | ρ μ OOF | ρ μ test | ρ CSV | Khác tập giữ |
| --- | --- | --- | --- | --- |
| S23-S16H | 0.980722 | 0.983093 | 0.961963 | 41 |
| S23-S21P | 0.990078 | 0.992315 | 0.979073 | 25 |
| S16H-S21P | 0.990612 | 0.99278 | 0.982922 | 20 |

S21P và S21H có AUC L2_true lịch sử 0,82774 và 0,82886. S16H đạt 0,82472. Không có bộ dự đoán tách tác giả đồng nhất cho mọi nguồn S23. Các điểm dưới đây là mixed CV. Chênh lệch Public giữa S23, S24 và S25 chưa đủ để kết luận nguyên nhân.

## Chọn chính sách

A dùng S23, S16H và S21P. B chỉ dùng hai nguồn đầu. C thay hai nguồn cuối của A bằng bản bỏ GBDT tầng hai. D trộn đều S23 mixed_dual với drop_D_nested. Thử cả hai đầu S23 cho A–C. Trọng số lồi bước 5%, so với trọng số cố định. Nhiệt độ học từ dự đoán ngoài mẫu của năm fold trong. Chỉ LPNMR dùng hiệu chỉnh Bayesian theo năm, chênh lệch ngoài LPNMR bằng 0. Đổi nhãn fold ngoài cho Δ OOF bằng 0 với nguồn cố định.

Ước lượng tỷ lệ dương theo hội nghị và năm từ train, dùng tỷ lệ hội nghị khi thiếu năm. Chỉ trên test, nội suy độ dịch logit chung và riêng theo α. Chọn k bài theo p đã dịch × (gain + γ), xếp hạng bằng 10μ gốc. Độ lệch là chênh lệch tuyệt đối lớn nhất giữa xác suất trung bình đã dịch và tỷ lệ kỳ vọng của từng hội nghị, tính theo điểm phần trăm.

2474/3500 chính sách đạt mọi ngưỡng. Dùng cùng 1.000 mẫu 596 bài chia đôi. Tối đa hóa Mean + 0,50 P10 + 0,45 AUC + 0,35 CondRho − 0,55 CalLL. Khi bằng điểm chọn độ lệch nhỏ hơn. α không tác động OOF. Trọng số trong bảng là trung bình năm fold.

| Nhánh | % | γ | α | k | AUC | ρ+ | CalLL | Mean298 | P10 | Lệch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_unified_nested | 30/26/44 | 0.0 | 0.5 | 331 | 0.835696 | 0.599473 | 1.120082 | 0.631025 | 0.606464 | 0.6675 |
| B_dual_nested | 35/65 | 0.5 | 0.5 | 331 | 0.833501 | 0.599475 | 1.121777 | 0.630656 | 0.606306 | 0.6988 |
| C_unified_fixed0 | 35/35/30 | 0.5 | 0.5 | 330 | 0.835049 | 0.599714 | 1.120343 | 0.630622 | 0.606293 | 0.6473 |
| D_dual_fixed0 | 50/50 | 0.35 | 0.5 | 331 | 0.832708 | 0.600002 | 1.124324 | 0.62917 | 0.604323 | 0.7383 |

| Nguồn | CAV/KR/LICS/LPNMR | Hạng | Δ S23/S16H/S21P | Giữ khác cả hai | Bỏ khác cả hai |
| --- | --- | --- | --- | --- | --- |
| S23 | 102/117/77/36 | 7/20/30/54/47/43/53 | 0/41/25 | ∅ | ∅ |
| S16H | 97/121/74/35 | 10/13/16/20/18/52/64 | 41/0/20 | ∅ | ∅ |
| S21P | 97/120/73/35 | 8/13/17/36/31/50/59 | 25/20/0 | ∅ | 800/1988 |
| S25 | 105/120/71/36 | 8/12/18/26/27/38/62 | 38/31/27 | 1989/2102/1534/2437/2205/885/2305/1723 | 2898/2796/828/1988/2676/2430 |
| A | 100/122/74/35 | 8/14/18/37/32/48/60 | 19/22/6 | ∅ | ∅ |
| B | 99/121/77/34 | 9/15/17/33/26/48/62 | 31/16/14 | 2437/2205 | 1349 |
| C | 101/118/77/34 | 9/14/18/37/33/50/61 | 22/29/13 | 2437/2205/2305 | 1349/800 |
| D | 101/119/76/35 | 8/12/22/42/37/43/59 | 15/28/12 | 2437 | ∅ |

Hạng theo thứ tự 1648, 1627, 1710, 1747, 1837, 1925, 751. ID 1372 hạng 152 và 1626 hạng 5. Đủ 16 tiêu đề bằng 0. Đồng thuận chỉ phục vụ chẩn đoán, không sửa điểm cá nhân.

## LD5 và tái lập

Ưu tiên B_dual_nested để đa dạng hóa với 16 thay đổi so với LD4, ρ = 0,989845. C khác 13 bài. Nếu muốn giữ gần LD4, A với k = 330 chỉ thay đổi một bài. Các dự đoán nằm trong [NPZ](../artifacts/session26_ld4/oof_and_test_predictions_s26.npz), kèm [JSON](../artifacts/session26_ld4/ensemble_summary_s26.json), [lưới](../artifacts/session26_ld4/grid.csv) và [cấu hình](../configs/session26_ld4.yaml).

```powershell
$env:HF_HUB_OFFLINE="1"
$env:CUDA_VISIBLE_DEVICES="-1"
$env:OPENAI_API_KEY=""
$env:GOOGLE_API_KEY=""
$env:GEMINI_API_KEY=""
uv run --offline --no-sync python main.py --mode evaluate --config configs/session26_ld4.yaml --profile laptop --seed 42
if ($LASTEXITCODE) { throw "S26 replay failed" }
Get-FileHash submissions/submission.csv -Algorithm SHA256
```

Đã tái lập trùng SHA-256 trên CPU ngoại tuyến. `uv run pytest -v tests/test_session26_ld4.py` đạt 4/4, gồm kiểm tra tệp trong môi trường chặn mạng.
