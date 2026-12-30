# 30-12-26 · Sửa attack và gắn duo v2 vào mọi model FL

Câu hỏi: **duo-status có giúp được các model FL khác, hay chỉ hợp với FedHEP?**

Mọi thay đổi nằm trong folder này. `../fedhep_plus/` giữ nguyên như lúc chạy ngày 24/12 (AttNN cũng dùng nó), package mới `duo_fl/` import lại detector, counter và các attack từ đó.

| File | Nội dung |
|---|---|
| `duo_fl/attack_fix.py` | Bản sửa của `sign_flip`, `gradient_ascent`, `random_noise` |
| `duo_fl/defense.py` | `DuoAggregator`: gắn duo vào bước aggregate của server |
| `duo_fl/run.py` | Danh sách job, chạy một job, theo dõi BatchNorm |
| `duo_fl/summarize.py`, `duo_fl/figures.py` | Bảng và hình; gộp được output của cả 3 notebook |
| `duo_fl_A_*.ipynb`, `duo_fl_B_*.ipynb`, `duo_fl_C_*.ipynb` | Notebook Kaggle |
| `duo_fast_1_*.ipynb`, `duo_fast_2_*.ipynb` | Notebook Kaggle bản nhanh, xem mục 4 |
| `test_duo_fl.py` | Kiểm tra nhanh, không cần train |

## 1. Bug đã sửa

| Attack | Bản cũ (`src/core/updater.py`) | Bản mới |
|---|---|---|
| `sign_flip`, `gradient_ascent`, `random_noise` | Sửa cả vector weight, gồm phương sai của BatchNorm. Phương sai âm → output NaN → luôn đoán lớp 0 | Chỉ sửa tham số train được mà client thật sự gửi lên |
| `label_flip` | Chỉ đổi nhãn lúc train, không dính bug | Giữ nguyên |
| ALIE, IPM, Min-Max, Min-Sum, Min-Sum + jitter | Không dính bug từ 24/12 (B4) | Giữ nguyên. Riêng FedBABU: không tính attack trên phần head, vì head không được gửi |

- Công thức attack không đổi: sign flip vẫn là `−1.5 × delta`.
- **Kết quả sign flip trước ngày này không dùng được để so sánh.** FedHEP không defense, FedBABU và FedRS bị sập vì NaN, nên mức tăng của mọi defense bị thổi phồng.
- Mỗi run giờ ghi lại phương sai BatchNorm nhỏ nhất sau từng round. Bảng tổng kết đếm số run có phương sai ≤ 0, nên lỗi kiểu này không thể lọt mà không ai biết.
- **Sau khi sửa, sign flip vẫn có thể làm sập model, và đó là kết quả thật.** Thử FedRS trên CIFAR-10, 2000 ảnh, 8 round, một seed: f = 3 vẫn học (28.4%, bản sạch 38.2%), f = 4 đoán đúng một lớp suốt 8 round (9.0%). Tính lại BatchNorm từ dữ liệu sạch cũng không cứu được f = 4, nên lỗi nằm ở chính weight bị đầu độc, không phải ở NaN.
- Giới hạn: detector không chấm điểm BatchNorm. Attacker cố ý đầu độc BatchNorm là một attack khác, chưa nằm trong nghiên cứu này.

## 2. Core idea của 4 model

Cả bốn đều có một server: gửi model xuống, client train, server lấy trung bình có trọng số theo số mẫu. Chúng khác nhau ở phần được chia sẻ và phần giữ riêng.

| Model | Ý tưởng chính | Client gửi lên | Giữ riêng | Model dùng để đo accuracy |
|---|---|---|---|---|
| **FedAvg** (McMahan 2017) | Mỗi client train vài bước rồi lấy trung bình; một model chung cho tất cả | Toàn bộ model | Không có | Model chung |
| **FedRS** (Li & Zhan 2021) | Non-IID làm client đẩy sai classifier của những lớp nó không có. Lúc train, nhân logit của các lớp thiếu với α = 0.5 để giảm lực đẩy đó | Toàn bộ model | Không có | Model chung |
| **FedBABU** (Oh 2022) | Lấy trung bình classifier là có hại khi non-IID. Trong FL chỉ train phần thân, head để cố định ở giá trị ngẫu nhiên; cuối cùng mỗi client mới fine-tune head của mình | Phần thân (head gửi số 0) | Head | Thân chung + head fine-tune 3 epoch |
| **Ditto** (Li 2021) | Mỗi client có thêm model cá nhân, được kéo về gần model chung bằng phạt `λ/2 · ‖v − w‖²`, λ = 0.05 | Model chung đã train (như FedAvg) | Model cá nhân | Model cá nhân |

## 3. Gắn duo v2 như thế nào

Chỉ chen vào **đúng một chỗ: ngay trước khi server lấy trung bình**. Không sửa cách train, loss, phần riêng tư hay cách đo của model nào.

```
client gửi w_i  →  Δ_i = w_i − w_server
                →  detector v2 chấm p_i  (e_dir, e_norm, e_dup)
                →  counter 3-bit: sạch +1, bị cờ −4, Accept khi c ≥ 4
                →  bỏ các client bị Ignore
                →  aggregator gốc của model đó
```

- Client bị Ignore vẫn nhận model mới, vẫn train và vẫn được chấm điểm, nên quay lại được.
- Nếu mọi client đều bị Ignore, server giữ model cũ của round đó.
- **Không chỉnh lại ngưỡng cho từng model.** Dùng đúng bộ số của FedHEP; nếu phải chỉnh riêng thì không gọi là áp dụng chung được.

| Model | Detector chấm phần nào | Dự đoán (chưa kiểm chứng) |
|---|---|---|
| FedAvg | Toàn bộ tham số train | Lợi nhiều nhất, vì accuracy đo thẳng trên model chung |
| FedRS | Toàn bộ tham số train | Giống FedAvg |
| FedBABU | Chỉ phần thân; bỏ head, nếu không các số 0 giống nhau làm `e_dup` cao giả | Lợi, vì phần thân bị đầu độc thì head fine-tune không cứu được |
| Ditto | Toàn bộ tham số của model chung, không động tới model cá nhân | Lợi ít hơn, vì attack chỉ ảnh hưởng model cá nhân gián tiếp qua λ |

## 4. Thí nghiệm

CIFAR-100, Dirichlet α = 0.5, 15 client, 25 round, seed 42/43/44; attack: label flip, sign flip, Min-Sum, Min-Sum + jitter. Chạy lại toàn bộ, không dùng lại số cũ.

| Bản | FedHEP v5.1 | FedAvg, FedBABU, FedRS, Ditto |
|---|---|---|
| Không defense | f = 0, 2, 3, 4, 6, 7 | f = 0, 2, 3, 4, 6, 7 |
| Duo v2 | f = 0, 2, 3, 4, 6, 7 | f = 0, 2, 3, 4, 6, 7 |
| Oracle (biết trước ai là attacker) | f = 0, 3, 6 | f = 0, 3, 6 |
| Duo v1, v1 + sửa cluster, v2 chỉ dùng ngưỡng | f = 0, 3, 6 | không chạy |

| Notebook | Model | Số run | Ước tính trên T4 x2 |
|---|---|---|---|
| A | FedHEP, FedAvg | 387 | 8.9 giờ |
| B | FedBABU, FedRS | 306 | 7.8 giờ |
| C | Ditto | 153 | 6.7 giờ |

Tổng 846 run, khoảng 23.4 giờ. Mỗi notebook chạy f = 0, 3, 6 trước. Đặt `SCOPE = "core"` để chỉ chạy phần đó (486 run, khoảng 13.3 giờ).

Gộp kết quả khi đã tải về:

```powershell
$env:PYTHONPATH = "oreh/duo_status_defense/30-12-26"; python -m duo_fl.summarize oreh/duo_status_defense/30-12-26/merged <folder output A> <folder output B> <folder output C>
```

### Bản nhanh (chạy ngày 30/12, xong trước 13h)

`duo_fast_1_*.ipynb` (159 run, khoảng 4.0 giờ) và `duo_fast_2_*.ipynb` (114 run, khoảng 3.7 giờ), chạy song song, tự dừng lúc 12:15.

- Cách train không đổi: 25 round, 3 seed, 10000 ảnh.
- Chỉ có f = 0, 3, 6. Các f = 2, 4, 7 của duo v2 trên 4 model mới sẽ chưa có.
- Không chạy lại run ngày 24/12 nào không dính bug: FedHEP (trừ sign flip), và bản không defense của FedRS, Ditto, FedBABU (trừ sign flip; FedBABU trừ cả Min-Sum + jitter). Code của các run này không đổi từ hôm đó (cùng `code_version` 5d0915d8580d).
- Không chạy oracle khi f = 0, vì không có ai để bỏ thì oracle trùng với bản không defense.
- Duo v1 và hai bản phụ chưa có số sign flip mới.

Gộp với kết quả 24/12 trên máy (cột `source` trong `all_summary.csv` ghi run nào lấy từ ngày nào):

```powershell
$env:PYTHONPATH = "oreh/duo_status_defense/30-12-26"; python -m duo_fl.summarize oreh/duo_status_defense/30-12-26/merged <folder output 1> <folder output 2> --old oreh/duo_status_defense/24-12-26/24-12-26_duo_v2_fedhep oreh/duo_status_defense/24-12-26/24-12-26_duo_v2_baselines
```

## 5. Khi nào được nói "áp dụng được cho model này"

Chốt **trước khi có kết quả**, tính trên f = 3 và 6 (`all_gain_by_model.csv`):

1. `gain_worst_seed > 0`: có lợi ở cả 3 seed.
2. `recovered ≥ 0.8`: lấy lại được ít nhất 80% mức tăng của oracle.
3. `clean_change ≥ −1`: không có attacker thì mất không quá 1 điểm.

| Kết quả | Cách đọc |
|---|---|
| Đạt cả 3 | Duo áp dụng được cho model đó |
| `oracle_gain` cao, `recovered` thấp | Lọc có ích, nhưng detector không hợp model đó |
| `oracle_gain` dưới 1 điểm | Model đó vốn ít bị attack ảnh hưởng, không có gì để cứu |

**Phạm vi được claim:** nếu cả 5 model đều đạt, câu đúng là "duo-status cải thiện cả 5 phương pháp FL đã thử, không cần chỉnh lại tham số". Không nói được "mọi model FL", vì chưa thử:

- Phương pháp có nhiều model trên server (IFCA) hoặc gửi thêm biến khác (SCAFFOLD); `DuoAggregator` báo lỗi với hai loại này.
- FL không có server, hoặc dùng secure aggregation (server không thấy từng update).
- Chỉ một phần client tham gia mỗi round, dataset khác, hoặc mức non-IID khác.
