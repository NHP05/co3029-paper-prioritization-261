# Session 27 · Last Dance 5 (Final Submission 3 of 3 — Precision-Tight Pure Duo, 0% S21P)

Chọn **B_unified_fixed1** (`40% S23_unified + 60% S16H_orig`, `0% S21P`, `0% SPECTER2`, `0% LLM`), giữ **328/596 (`55.03%`)** tại `gamma = 0.0`, `alpha = 0.50`. [Bản lưu trữ có điểm](../submissions/archive/session27_ld5_066524.csv) và [bản khóa bất biến](../submissions/archive/session27_ld5_final.csv) trùng SHA-256 `a69610618b4a0792f77998a73d41e492fd77d9d6a76dbb023013893028276cb0`. S26 LD4 đạt **0.66563** (`submissions/archive/session26_ld4_066563.csv`); S27 LD5 đạt **0.66524** trên Public LB. Hai bản chốt Private LB chính thức (100% 0-LLM, 0-API, tái lập CPU ngoại tuyến): **Final #1 = S23 LD1 (`0.66842`, live `submissions/submission.csv`)** và **Final #2 = S16 Hedge (`0.66810`, trực giao `41` biên, `r = 0.962`)**.

## 1. Bối cảnh & Chẩn đoán S26 LD4 (`0.66563`)

- `S26_A_unified_nested` (`30% S23 + 26% S16H + 44% S21P`, `K = 331`, `alpha = 0.50`) phục hồi `+0.00293` so với S25 (`0.66270`) nhưng vẫn thấp hơn S21P (`0.66732`) và S23 (`0.66842`) vì hai nguyên nhân:
  1. Trọng số `44% S21P` chi phối thứ hạng (`Spearman = 0.99833` trong nhóm 325 bài giữ của S21P) trong khi nới biên thêm 6 bài xác suất thấp (`K = 325 -> 331`), pha loãng `Q`.
  2. Chưa kiểm thử phép trộn **Pure Duo thuần (`0% S21P`, `0% SPECTER2`, `0% LLM`)** chỉ kết hợp 2 nhà vô địch 0-LLM vượt `0.668+` (`S23 0.66842` và `S16H 0.66810`, trực giao `41` bài khác biệt) trong dải cắt chính xác chặt `K ∈ {325, 326, 327, 328}`.

## 2. Lưới Tuyển chọn Pure-Duo (`8` Mảng `B_*` × `4` `K` × `3` `γ` × `2` `α` = `192` Cấu hình)

- Đọc trực tiếp 8 mảng xác suất ngoài mẫu và kiểm tra `B_*` đã hiệu chuẩn lồng nhau từ [NPZ S26](../artifacts/session26_ld4/oof_and_test_predictions_s26.npz) (tách riêng bản sạch 0-S21P vào [NPZ S27](../artifacts/session27_ld5/oof_and_test_predictions_s27.npz)), không huấn luyện lại, `delta_oof = 0.0`, `non_lpnmr_max_abs_diff = 0.0`, `0` gọi API, `0` GPU.
- Dùng cùng 1.000 mẫu 596 bài chia đôi (2.000 split 298 bài, `seed = 42`), tối ưu hàm mục tiêu thống nhất `Mean298 + 0.50 P10 + 0.45 AUC + 0.35 CondRho - 0.55 CalLL` ưu tiên `gamma = 0.0` (Định lý 1 chính xác theo `mu_i`), yêu cầu đạt toàn bộ cổng forensic (`16/16` tiêu đề `= 0.0`, `cav ∈ [96, 101]`, `lics ∈ [73, 77]`, `lpnmr <= 36`, `max_drift <= 0.90pp`, 6 bài CAV DNN `<= #55`, `ID 751 <= #65`, `ID 1372 & 1626 > 0`, `BD = 0`, `BK = 0`, `flips_vs_S26A >= 4`).
- Có **60/192** cấu hình vượt qua toàn bộ cổng; **B_unified_fixed1 (`40/60`, `K=328`, `gamma=0.0`, `alpha=0.50`)** đứng #1 tuyệt đối trên toàn lưới (`Score = 0.901290`, kể cả khi so với mọi cấu hình `gamma > 0`), cân bằng chính xác trung điểm `20/21` giữa S23 và S16H.

### Bảng Top-6 Pure-Duo (`0% S21P`) so với 4 Mốc Lịch sử

| Hạng / Mốc | Cấu hình (`w`, `K`, `γ`, `α`) | Mean298 | P10 | AUC | CondRho | CalLL | Score | Win vs S23 | CAV/KR/LICS/LPNMR | Drift (pp) | BD/BK | Flips `S23/S16H/S21P/S26A` | 7 Hạng Monitor (`1648/1627/1710/1747/1837/1925/751`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| **#1 S27 LD5 (LIVE)** | **`B_unified_fixed1` (`40/60`, `328`, `0.0`, `0.50`)** | `0.630268` | `0.605844` | `0.833286` | `0.600179` | `1.121712` | **`0.901290`** | `66.75%` | `98/120/75/35` | `0.6905` | `0/0` | `20/21/7/5` | `9/15/17/36/30/48/61` |
| #2 Pure-Duo | `B_unified_fixed1` (`40/60`, `328`, `0.0`, `0.35`) | `0.630268` | `0.605844` | `0.833286` | `0.600179` | `1.121712` | `0.901290` | `66.75%` | `99/120/74/35` | `0.8976` | `0/0` | `22/19/7/5` | `9/15/17/36/30/48/61` |
| #3 Pure-Duo | `B_dual_nested` (`35/65`, `328`, `0.0`, `0.50`) | `0.630324` | `0.605788` | `0.833501` | `0.599475` | `1.121777` | `0.901133` | `67.05%` | `99/121/73/35` | `0.6988` | `0/0` | `24/17/5/5` | `9/15/17/33/26/48/62` |
| #4 Pure-Duo | `B_unified_fixed1` (`40/60`, `327`, `0.0`, `0.50`) | `0.630173` | `0.605642` | `0.833286` | `0.600179` | `1.121712` | `0.901094` | `66.50%` | `98/120/74/35` | `0.6905` | `0/0` | `21/20/6/4` | `9/15/17/36/30/48/61` |
| #5 Pure-Duo | `B_unified_fixed1` (`40/60`, `327`, `0.0`, `0.35`) | `0.630173` | `0.605642` | `0.833286` | `0.600179` | `1.121712` | `0.901094` | `66.50%` | `99/120/73/35` | `0.8976` | `0/0` | `23/18/6/6` | `9/15/17/36/30/48/61` |
| #6 Pure-Duo | `B_dual_fixed1` (`40/60`, `328`, `0.0`, `0.50`) | `0.630108` | `0.605636` | `0.833393` | `0.599790` | `1.121672` | `0.900960` | `65.65%` | `99/120/74/35` | `0.6929` | `0/0` | `22/19/7/5` | `9/14/17/35/27/48/62` |
| *Ref S23 (`0.66842`)* | `unified` (`332`, `0.80`, `0.0`) | `0.628060` | `0.602895` | `0.828403` | `0.599739` | `1.136613` | — | — | `102/117/77/36` | `4.3716` | `0/0` | `0/41/25/19` | `7/20/30/54/47/43/53` |
| *Ref S16H (`0.66810`)* | `orig` (`327`, `0.0`, `0.50`) | `0.631977` | `0.607489` | `0.831710` | `0.597170` | `1.125712` | — | — | `97/121/74/35` | `0.7873` | `0/0` | `41/0/20/22` | `10/13/16/20/18/52/64` |
| *Ref S21P (`0.66732`)* | `s21` (`325`, `0.0`, `0.50`) | `0.630293` | `0.605617` | `0.837783` | `0.597348` | `1.119744` | — | — | `97/120/73/35` | `0.6957` | `0/2` | `25/20/0/6` | `8/13/17/36/31/50/59` |
| *Ref S26A (`0.66563`)* | `A_unified_nested` (`331`, `0.0`, `0.50`) | `0.631025` | `0.606464` | `0.835696` | `0.599473` | `1.120082` | — | — | `100/122/74/35` | `0.6675` | `0/0` | `19/22/6/0` | `8/14/18/37/32/48/60` |

## 3. Bảng Chênh lệch Biên Chính xác (`S27 LD5` vs `S26 LD4 0.66563` — `5` Bài Đổi Trạng thái)

| Hành động | Paper ID | Hội nghị | Phiếu `S23 / S16H / S21P` | `p_gate` / `mu` (S27) | Tiêu đề |
|---|---:|---|---|---:|---|
| **DROPPED** | `1964` | `cav` | `KEEP / DROP / DROP` | `0.5334 / 0.2304` | Reachability Analysis for AWS-Based Networks. |
| **DROPPED** | `1178` | `kr` | `KEEP / DROP / DROP` | `0.4618 / 0.2195` | DATA - Differential Address Trace Analysis. |
| **DROPPED** | `1736` | `cav` | `KEEP / DROP / KEEP` | `0.5090 / 0.2187` | A Cascade of Checkers for Run-time Certification of Local Robustness. |
| **DROPPED** | `912` | `kr` | `DROP / KEEP / KEEP` | `0.5411 / 0.2301` | Ordinal Polymatrix Games with Incomplete Information. |
| **ADDED** | `3008` | `lics` | `KEEP / DROP / DROP` | `0.5814 / 0.2312` | The algebraic dichotomy conjecture for infinite domain Constraint Satisfaction Problems. |

## 4. Tái lập Ngoại tuyến CPU & Kiểm chứng

Các tệp bàn giao: [cấu hình](../configs/session27_ld5.yaml), [NPZ S27](../artifacts/session27_ld5/oof_and_test_predictions_s27.npz), [JSON tóm tắt](../artifacts/session27_ld5/ensemble_summary_s27.json), [bảng lưới](../artifacts/session27_ld5/grid_s27.csv), [bộ kiểm thử](../tests/test_session27_ld5.py).

```powershell
$env:HF_HUB_OFFLINE="1"
$env:CUDA_VISIBLE_DEVICES="-1"
$env:OPENAI_API_KEY=""
$env:GOOGLE_API_KEY=""
$env:GEMINI_API_KEY=""
uv run --offline --no-sync python main.py --mode evaluate --config configs/session27_ld5.yaml --profile laptop --seed 42
if ($LASTEXITCODE) { throw "S27 replay failed" }
Get-FileHash submissions/submission.csv -Algorithm SHA256
```

Đã tái lập trùng khớp 100% SHA-256 `a69610618b4a0792f77998a73d41e492fd77d9d6a76dbb023013893028276cb0` trên CPU ngoại tuyến (`ID 1372 = #148`, `ID 1626 = #5`, `16/16` tiêu đề `= 0.0`).
