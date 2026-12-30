# Duo-status v2 · Plan cải thiện, bug và protocol chạy

Cập nhật: 2026-12-23. Trạng thái: **đã code B1–B6 và duo v2; A và B chạy song song bằng `duo_v2_fedhep.ipynb` (234 job, có thêm arm `duo_v1_momfix`) và `duo_v2_baselines.ipynb` (189 job)**.

Phạm vi: cải thiện duo-status, sửa bug, chạy so với FedBABU / FedRS / Ditto / FedHEP không defense. Không chạy thuật toán của teammate; chỉ so accuracy với số teammate báo, nên hai bên phải dùng chung protocol ở Mục 4.

Số liệu trong file này lấy từ `../results/run2_kaggle_fedhep/` (seed 42), trừ chỗ ghi "giả lập". Các con số "replay" là tính lại quyết định trên feature đã log, **không phải** kết quả train lại.

## 1. Hiện trạng

- Trên attack cũ, counter đã bắt gần hết: accept nhầm khoảng 0.5% lượt tấn công, ignore nhầm khoảng 1% lượt của client lành. Vì vậy sửa riêng counter khó tăng accuracy trên các attack này.
- Nhiễu giữa các run lớn: v5.1 + counter với 3 attacker cho 44.1 (gradient_ascent) đến 46.6 (random_noise), dù cả hai run đều chặn 100% attacker và có cùng client lành. Chênh dưới khoảng 2 điểm ở 1 seed chưa nói lên gì.
- Phần còn cải thiện được: bug làm chậm Parent head, ignore nhầm client lành, và attacker không gửi vector trùng nhau.

## 2. Bug và lỗ hổng

| # | Vấn đề | Chỗ | Ảnh hưởng | Cách sửa (chỉ trong `oreh/`) |
|---|---|---|---|---|
| B1 | Client bị Ignore vẫn được đếm vào cỡ cluster `n_k`. Với `cluster_momentum_beta = -1`, `beta = 1 − n_active/n_k`, nên Parent head bị kéo về bản cũ dù mọi client đều tham gia | `src/core/hierarchical_ensemble_engine.py`, `_aggregate_clusters` và `_apply_cluster_momentum` | Chỉ hại bản **có** defense. Ví dụ cluster 4 client lành + 3 attacker bị Ignore: beta ≈ 0.43 mỗi round | Override trong `PlusEngine`: không đếm client bị Ignore ở round đó |
| B2 | `e_dir` chỉ phạt client **xa** tâm. ALIE / Min-Max / Min-Sum lại nằm **quá gần** tâm (e_dir 0.06–0.15, client lành khoảng 0.8), nên việc bắt chúng phụ thuộc vào `e_dup` | `fedhep_plus/detector.py`, `probabilities` | Bỏ `e_dup` thì tỉ lệ bắt còn 36–47% | Chấm `e_dir` hai phía |
| B3 | `e_norm` quá nhạy (sàn MAD 0.02) | như trên | Gây 95/99 lần cờ nhầm client lành; 85 lần rơi vào client 4, 9, 11 | Sàn riêng cho `e_norm` = 0.05 |
| B4 | ALIE / IPM / Min-Max / Min-Sum ghi đè **cả BatchNorm buffer** ở baseline, còn ở FedHEP thì không | `fedhep_plus/baseline_engine.py`, `_poison` | Baseline bị tấn công khác FedHEP, so sánh không công bằng | Chỉ tấn công trainable parameter ở cả hai |
| B5 | Với 4 attack trên, `open_acc` của baseline tính cả attacker, của FedHEP thì không. `drop_vs_clean` cũng so hai tập client khác nhau | `fedhep_plus/kaggle_tools.py`, `summary_row`, `write_tables` | Lệch cỡ 1 điểm | Dùng client lành ở mọi method; clean lấy trên cùng client đó |
| B6 | `round(0.5 × 15) = 8`, tức 53% attacker | `fedhep_plus/compare_runner.py` | Quá nửa thì median thuộc về attacker. Giả lập: bắt 0%, cờ 100% client lành | Job nhận thẳng số attacker `f` |
| B7 | Parent head và BN buffer được aggregate nhưng **không được chấm điểm** | `fedhep_plus/engine.py`, `score_index` | Attacker chỉ đầu độc Parent sẽ lọt | Để sau, xem Mục 6 |

## 3. Duo-status v2

1. **Sửa B1.**
2. **Detector v2:** `e_dir` hai phía + sàn `e_norm` 0.05 (B2, B3).
3. **Counter 3-bit:** `c_max = 7`, Accept khi `c ≥ 4`, sạch +1, bị cờ −4. Counter 2-bit hiện tại trùng với luật `p > 0.5` ở 99.8% quyết định, nên gần như không có bộ nhớ.

Replay trên v5.1, tất cả attack. "Không e_dup" là phép thử thô cho attacker không trùng vector.

| Detector + luật | Accept nhầm attacker | Ignore nhầm client lành | Accept nhầm (không e_dup) | Ignore nhầm (không e_dup) |
|---|---|---|---|---|
| Hiện tại + 2-bit (+1/−2) | 0.43% | 1.35% | 27.29% | 1.95% |
| v2 + ngưỡng `p > 0.5` | 0.57% | 0.50% | 2.93% | 0.78% |
| v2 + 2-bit (+1/−2) | 0.43% | 0.66% | 2.29% | 1.03% |
| **v2 + 3-bit (+1/−4)** | **0.36%** | **0.94%** | **1.29%** | **1.41%** |

Giới hạn: sàn 0.05 và cấu hình 3-bit được chọn trên chính log seed 42 này, nên phải xác nhận trên seed 43, 44. Bỏ `e_dup` cũng không giống hẳn attack có jitter, vì jitter làm `e_dir` thay đổi theo.

## 4. Protocol chung (gửi teammate)

| Mục | Giá trị |
|---|---|
| Data / model | CIFAR-100, ResNet-9, Dirichlet α = 0.5 (`moderate`) |
| Clients / rounds | 15 (tham gia đủ) / 25 |
| Local | 3 steps, batch 32, lr 0.05 |
| Train / test subset | 10000 / 3000, fp32 |
| Seed | 42, 43, 44 |
| Số attacker `f` | 0, 2, 3, 4, 6, 7 (0, 13.3, 20, 26.7, 40, 46.7%) |
| Attacker | `RandomState(seed + 7919).choice(15, f, replace=False)` |
| Attack | `label_flip`, `sign_flip`, `minsum`, `minsum_jitter`, cài từ `fedhep_plus` |
| Accuracy | Open-set, trung bình không trọng số trên **client lành**, trung bình 5 round cuối, rồi mean ± std theo seed |

Base model của teammate phải là FedHEP v5.1 (`topo_v51_bal_dl`). Nếu khác, chỉ so được độ sụt so với clean của từng bên. Nên đối chiếu dòng clean không defense trước: lệch nhiều nghĩa là hai bên chưa cùng setting.

`minsum_jitter` (`fedhep_plus/jitter.py`) là Min-Sum cộng nhiễu độc lập cho từng attacker, rồi scale về median norm của client lành. Lượng nhiễu được chọn mỗi round sao cho hai attacker giống nhau ngang mức hai client lành, nên `e_dup` gần như mất tác dụng. Nhiễu cũng làm phần độc yếu đi và kéo `e_dir` về gần client lành, nên duo v2 **có thể không bắt được** attack này; đọc accuracy cùng với confusion matrix.

## 5. Thí nghiệm

**A. Ablation** (v5.1; clean + 4 attack × f ∈ {3, 6}; 3 seed; 108 run, ~5.0 GPU-giờ)

| Arm | Trả lời câu gì |
|---|---|
| Duo v1 (hiện tại, chưa sửa B1) | Mốc cũ |
| v2 detector + ngưỡng | Bộ nhớ của counter có ích không |
| **Duo v2 đầy đủ** | |
| Oracle (bỏ đúng attacker) | Mốc trên của mọi cách lọc |

**B. So với SOTA** (clean + 4 attack × 5 mức f; 3 seed; 315 run, ~18.1 GPU-giờ): FedHEP v5.1, FedHEP v5.1 + duo v2, FedBABU, FedRS, Ditto.

Tổng ~23 GPU-giờ, tức ~11.6 giờ trên T4 × 2, chia 2 lần commit Kaggle. Ước lượng theo giây/run của lần trước; FedRS chưa đo, tạm tính bằng FedRoD.

Arm phụ `topo_v51_bal_dl_duo_v1_momfix` (v1 + chỉ sửa B1) đã có trong runner nhưng không nằm trong A. Chạy thêm nó (27 run, ~1.3 GPU-giờ) nếu cần tách phần tăng do B1 với phần do detector/counter.

**Bảng và hình:** accuracy theo `f` cho từng attack; confusion matrix theo (client, round) cho các arm duo-status. Baseline không có accept/ignore nên không có confusion matrix.

**Duo v2 được coi là tốt hơn v1 khi:** accuracy trung bình 3 seed ở attack tệ nhất cao hơn, và ở clean không thấp hơn quá 0.5 điểm. Nếu v2 đã sát oracle thì dừng tối ưu phần lọc.

## 6. Thứ tự làm

1. ~~Sửa B1–B6, thêm detector v2, counter 3-bit, oracle, `minsum_jitter`, chỉ số `f`.~~ Xong.
2. Push `oreh/`, rồi smoke test vài round trên CPU khi được yêu cầu.
3. Chạy A trên Kaggle. Chỉ chạy B sau khi A xác nhận v2.
4. Để sau: chấm điểm Parent head và BN buffer (B7, `../final_plan_dev.md` Mục 4), attack on-off, thử `f = 8` làm điểm gãy.
