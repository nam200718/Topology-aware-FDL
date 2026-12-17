# FedHEP+ · Final plan (dev)

Cập nhật: 2026-12-16. Deadline chạy xong thí nghiệm: chiều 2026-12-17.

| Idea | Trạng thái | Việc tiếp theo |
|---|---|---|
| 1. Grandparent nodes | **Hoãn** | Không làm trước deadline. Xem `research/reports/Grandparent và detector cho FedHEP.md`, Phần 1 |
| 3. Accept/Ignore (saturating counter) | **Config đã chốt, chạy Kaggle** | Mục 1–3 bên dưới |
| 3b. Detect cả Parent head | **Thiết kế, chưa code** | Mục 4 |
| 2. Learned detector (NN) | **Bắt đầu sau khi Kaggle chạy** | Mục 5 |

---

## 1. Config chốt cho Kaggle (idea 3)

Khớp với `results/v5_development/tables/fedhep_v5_master.json` (`metadata`) và `scripts/run_v5_ablation_screen.py`, để dòng `clean` có thể đối chiếu trực tiếp với số của nhóm.

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Dataset / model | CIFAR-100 / ResNet-9 | master `metadata` |
| Regime | moderate (Dirichlet α = 0.5) | |
| Clients | 15, tham gia đủ mọi round | master `metadata` |
| Rounds / local steps / batch / lr | 25 / 3 / 32 / 0.05 | master `metadata` |
| Train / test subset | 10000 / 3000 | `run_v5_ablation_screen.py` dòng 150, 169 |
| Precision | strict fp32 | master `metadata` |
| Seed | 42 (một seed) | theo yêu cầu, ưu tiên độ phủ attack hơn số seed |

Code: `oreh/duo_status_defense/fedhep_plus/`. Notebook chạy nốt (bản dùng thật): `oreh/duo_status_defense/fedhep_plus_resume.ipynb`. Notebook đầu `fedhep_plus_pilot.ipynb` và script tạo nó giữ lại để tham khảo.

### Thí nghiệm duy nhất · Counter Accept/Ignore vs. FedHEP v4/v5 và 5 baseline

Câu hỏi: counter có cải thiện FedHEP v4 và v5 dưới attack không, và đứng ở đâu so với các baseline.

- **Phương pháp của bạn:** counter 2-bit bất đối xứng (`counter_asym`): +1 khi round sạch, −2 khi bị cờ, Accept khi counter ≥ 2, không loại vĩnh viễn.
- **Methods (9):** `topo_v4`, `topo_v4_counter_asym`, `topo_v51_bal_dl`, `topo_v51_bal_dl_counter_asym`, `fedbabu`, `fedrod`, `ifca`, `ditto`, `multikrum`.
- **Lý do chọn baseline:** FedBABU là baseline mạnh nhất trong master JSON (47.6 ở moderate, cao hơn v5). FedRoD (head chung + head cá nhân) và IFCA (mỗi cluster một model) gần kiến trúc FedHEP nhất. Ditto được thiết kế cho robustness. Multi-Krum đại diện cho robust aggregation. Đã bỏ FedAvg.
- **IFCA dưới attack:** IFCA có `run_round` riêng, nên dùng `IFCAEnginePlus` (`fedhep_plus/baseline_engine.py`). Mỗi attacker cộng delta độc vào model của cluster mà nó bắt đầu round. Mỗi cặp `X` / `X_counter_asym` giống hệt nhau, chỉ khác bật hay tắt counter.
- **Attacks (8):** `alie`, `ipm`, `minmax`, `minsum` (bốn attack mới, viết trong `fedhep_plus/attacks.py`), cộng bốn attack gốc của v5: `label_flip`, `sign_flip`, `gradient_ascent`, `random_noise`.
- **Rates:** 0 (chỉ `clean`), 0.2 (3 attacker), 0.3 (4 attacker). Lưu ý: 0.3 × 15 = 4.5, Python `round()` cho ra 4, nên tỉ lệ thật là **26.7%**. Báo cáo phải ghi theo số này.
- **Multi-Krum** được cho biết đúng số attacker (`krum_num_byzantine = f`). Đây là giả định có lợi cho Multi-Krum, phải ghi rõ trong báo cáo.
- **Eval mỗi round** (`EVAL_EVERY = 1`), để vẽ đường accuracy theo round.
- **Tổng:** 9 + 9 × 8 × 2 = 153 job.

Đã bỏ khỏi notebook: `sccf_ttt`, `soft`, `counter_sym`, `counter_sym_cut`, và hai scenario `on_off` / `delayed_onset`. Code của chúng vẫn còn trong `fedhep_plus/runner.py` nếu sau này cần làm ablation.

### Ước lượng thời gian

Dùng `mean_seconds_per_run` trong master JSON. Chưa rõ máy đo là GPU gì, và T4 có thể chậm hơn. Ước lượng: khoảng 12.7 GPU-giờ cho phần train, tức khoảng 6.3 h wall-clock trên T4 × 2, **cộng thêm** chi phí eval mỗi round (chưa đo). Nếu chạy quá 11 h, time budget sẽ dừng gọn và lần chạy sau resume tiếp. Nếu quá chậm thì đặt `EVAL_EVERY = 5`.

### Chạy, dừng và resume trên Kaggle

1. Chạy bằng **Save Version → Save & Run All (Commit)**, không chạy trong session tương tác. Run commit chạy nền, không cần mở trình duyệt, và `/kaggle/working` trở thành Output của version đó. Với session tương tác, file chỉ còn đến khi session tắt, trừ khi đã tải về trước.
2. **Time budget:** `TIME_BUDGET_H = 11.0`, tính từ cell config. Quá mốc này, notebook dừng các shard đang chạy. Job nào xong rồi thì giữ lại; kết quả được ghi qua file tmp rồi mới `os.replace`, nên không có file ghi dở. Sau đó notebook vẫn thu kết quả và nén zip trước khi chạm giới hạn 12 h của Kaggle.
3. **Resume:** tạo version mới, **Add Input → Notebook Output** của version trước, rồi chạy lại. Notebook tự chép các kết quả đã xong (từ thư mục `exp_results` hoặc từ file zip) và chỉ chạy những job còn thiếu. Kết quả của một phiên bản code khác có tên file khác, nên sẽ không bị trộn vào.
4. File zip `fedhep_plus_run_outputs.zip` nằm trong `/kaggle/working/fedhep_plus_pilot/`.

## 2. Kiểm tra tính hợp lệ trước khi đọc kết quả attack

Nếu dòng `clean` lệch hơn khoảng 2 điểm so với mốc trong master JSON, cần dừng lại tìm nguyên nhân trước khi tin các dòng có attack.

| Method (`clean`, moderate) | Mốc trong master JSON | Nguồn |
|---|---|---|
| `topo_v51_bal_dl` | 47.12 ± 0.23 (3 seed) | `cifar100_v5_3seed` |
| `topo_v4` | 46.57 (s42) | `cifar100_s42_baseline_anchors` |
| `fedbabu` | 47.60 | anchors |
| `ditto` | 42.10 | anchors |
| `fedrod` | 44.67 | anchors |
| `ifca` | 31.27 | anchors |
| `multikrum` | không có mốc | |

Các mốc này không thể khớp từng bit. Runner nạp dataset trước rồi mới seed lại (để kết quả không phụ thuộc thứ tự chạy job), nên dòng RNG khác với run gốc.

## 3. Đọc kết quả thế nào

**Câu hỏi chính:** so `X_counter_asym` với `X` ở cùng attack và cùng rate. Đó là phần cải thiện mà counter mang lại. Bảng cuối của notebook cho thêm `poison_accepted_pct`, `benign_ignored_pct` và `benign_ignored_at_end` của các run có counter, tức là cái giá phải trả (số client lành bị Ignore nhầm).

**So với baseline:** so mỗi method với dòng `clean` của chính nó (độ sụt khi bị tấn công), không so `open_acc` tuyệt đối giữa các method. Lý do: Reviewer 2/3 đã chỉ ra các method khác nhau về prediction rule và resource budget.

**Giới hạn phải ghi khi báo cáo:**
- Chỉ một seed. Độ lệch std giữa các seed của `clean` là 0.23 điểm, còn các run có attack chắc chắn nhiễu hơn. Chênh lệch dưới khoảng 1–2 điểm chưa đủ để kết luận.
- `p_i` là detector công thức, **chưa calibrate**. Ngưỡng 0.5 và 0.9 là chọn tay.
- ALIE / Min-Max / Min-Sum gửi **cùng một vector** cho mọi attacker. Vì vậy `e_dup` gánh gần hết việc phát hiện: test trước đó cho thấy bỏ `e_dup` thì AUC với ALIE tụt từ 1.0 xuống 0.05. Kết quả detection tốt ở đây **không** chứng minh được khả năng chống attacker có jitter.
- Chưa có adaptive attack nhắm vào chính detector này (Mục 4).

---

## 4. Detect cả Parent head (idea 3b): thiết kế, chưa code

### Lỗ hổng

`score_index` chỉ gồm backbone + Root, trong khi attack được ghi vào cả Parent head (`shared_index`). Một attacker trông sạch trên backbone + Root vẫn cài độc được vào Parent của cluster nó. Đây đúng là lỗ hổng Reviewer 1 nêu cho SCCF: tọa độ không được chấm mà vẫn được aggregate.

**Hiện tại:** Ignore là **theo client, toàn bộ update**. Client bị Ignore thì cả backbone, Root và Parent đều không được aggregate, nhưng client vẫn nhận model và vẫn được chấm điểm ở round sau. Hiện chưa có detection nào riêng cho Parent, và chưa có cơ chế Ignore ở cấp cluster.

### Hướng chọn: B + C

**B · Nhất quán Root–Parent trong cùng một client.** Client lành train Root và Parent trên cùng dữ liệu, cùng feature backbone, nên các hàng class đang active của hai head nên thay đổi cùng chiều. B là feature trong một client, không cần so với cluster, nên không bị đổ khi attacker chiếm đa số một cluster nhỏ (15 client / 3 cluster ≈ 5 client/cluster).

- Feature góc: `1 − cos(ΔRoot[active], ΔParent[active])`
- **Phải có thêm feature tỉ lệ norm:** `|log(‖ΔParent[active]‖ / ‖ΔRoot[active]‖) − baseline_i|`, với `baseline_i` là EMA riêng của từng client (giống `e_norm`). Lý do: cosine không phụ thuộc độ lớn. Attacker có thể đặt một nhiễu **nhỏ** trên Root và một nhiễu **lớn** trên Parent, sao cho góc vẫn khớp nếu Root update của nó vốn nhỏ. Chỉ khi có cả góc lẫn tỉ lệ norm thì attacker mới thật sự bị ép vào thế "lộ ở Root hoặc lộ ở Parent".
- Rủi ro: Root dùng balanced softmax và không mask, còn Parent dùng ACLM. Hai loss khác nhau nên tương quan giữa hai head không hoàn hảo. **Bước đầu tiên** là đo phân phối của hai feature này trên client lành ở các run `clean`, trước khi dùng chúng để chấm điểm.

**C · Chặn thiệt hại, không cần detect.** Aggregate Parent trong cluster bằng clip norm + trimmed mean. Đây là lưới an toàn khi B bị lừa.

### Khi Parent bị lộ thì Ignore ở cấp nào (chưa chốt)

| Phương án | Cách làm | Ưu | Nhược |
|---|---|---|---|
| P1 · Gộp vào một counter | `p_i = max(p_shared, p_parent)` đưa vào counter hiện có; lộ ở đâu cũng Ignore cả client | Đơn giản, bảo thủ, không thêm hyperparameter | Nếu B hay báo nhầm client lành, client đó mất luôn đóng góp backbone/Root |
| P2 · Counter riêng theo tầng | `c_shared` quyết định backbone+Root, `c_parent` quyết định Parent; lộ ở Parent thì chỉ bị loại khỏi aggregate Parent của cluster | Báo nhầm của B ít tốn kém hơn | Gấp đôi trạng thái; attacker thật vẫn đóng góp vào backbone/Root |
| P3 · Fallback cấp cluster | Nếu quá nhiều client trong một cluster bị cờ Parent, round đó **không cập nhật Parent** của cluster (giữ Parent cũ), để ensemble dựa vào Root | Giống LOO Parent gate có sẵn trong v5; khớp khuyến nghị "fallback về root" của report Grandparent | Một cluster mất cá nhân hóa trong round đó |

**Đề xuất:** bắt đầu với **P1 + P3**. Chỉ chuyển sang P2 nếu đo được tỉ lệ báo nhầm của B trên client lành là cao.

### Giả thuyết cần kiểm chứng

Giả thuyết: B (góc + tỉ lệ norm) buộc attacker phải lộ ở Root hoặc ở Parent.

Cách kiểm: viết một adaptive attack tối ưu cùng lúc ba điều kiện — (a) `p_shared` dưới ngưỡng, (b) feature B dưới ngưỡng, (c) độ hại tối đa trên Parent. Sau đó vẽ thiệt hại còn lại của cluster theo detection rate. Nếu attacker vẫn gây hại đáng kể mà không bị bắt, giả thuyết sai.

---

## 5. Idea 2 · Learned detector: điểm xuất phát

Theo `research/reports/Grandparent và detector cho FedHEP.md`, Phần 2. Các quyết định đã chốt khi interview:

- Train offline trên attack mô phỏng bằng công thức, sau đó **đóng băng hoàn toàn**.
- Input là **relational features** (cos tới robust centre, norm ratio, duplicate similarity, độ lệch theo từng layer), có attention giữa các client trong một round.
- `p_i` dùng theo cả hai cách: soft weight và counter, để so sánh.

Bước đầu tiên khi bắt tay vào:
1. Thiết kế tập feature. Thêm feature B ở Mục 4 cùng `e_sign`.
2. Gắn nhãn ở mức (client, round): chỉ round attacker thực sự tấn công mới là nhãn 1. Round "nghỉ" của `on_off` là nhãn 0.
3. Cổng G1: detector phải thắng **logistic regression trên cùng feature** và thắng feature đơn tốt nhất. Thua thì dừng.
4. Attacker phải có **jitter**. Nếu không, detector chỉ học được quy tắc "ai gửi vector trùng nhau".
5. Dataset nguồn: CIFAR-10 (+ FEMNIST). Target: CIFAR-100.
