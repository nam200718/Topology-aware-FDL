# FedHEP v4 / v5 / v5.1 hoạt động như thế nào

Tài liệu này mô tả **code đang chạy** ở commit `a8400c8`, không phải mô tả trong paper. Khi hai bên khác nhau, code được ưu tiên và chỗ khác được ghi ở [mục 7](#7-code-khác-paper-ở-đâu).

Cách đọc độ chắc chắn:

- Không có nhãn: đọc trực tiếp từ code, có link.
- **[Đã thử]**: đã gọi hàm thật trong repo với dữ liệu nhỏ hoặc tính lại bằng số.
- **[Suy luận]**: hệ quả rút ra từ code, chưa chạy thí nghiệm để xác nhận.

Không có thí nghiệm FL nào được chạy lại để viết tài liệu này. Mọi số accuracy lấy từ [fedhep_v5_master.json](../../results/v5_development/tables/fedhep_v5_master.json).

## 1. Ý chính

Mỗi client có **một backbone** và **ba linear head**. Backbone biến ảnh thành feature `h`. Mỗi head biến `h` thành logits, nhưng học ở một phạm vi khác nhau:

| Head | Học từ ai | Được aggregate ở đâu | Upload? |
|---|---|---|---|
| Root (`fc2_root`) | tất cả client | global | có |
| Parent (`fc2_parent`) | các client cùng cluster | cluster | có |
| Local (`fc2_local`) | chỉ client đó | không aggregate | không (v4 trở đi) |

Lúc inference, client trộn logits của ba head bằng bộ trọng số `[w_local, w_parent, w_root]` riêng của mình.

Ba head được khai báo ở [model.py:141](../../src/core/model.py#L141). Với ResNet-9 trong repo, `h` có 256 chiều (`base_channels=32`, nhân 8).

**Tên gọi dễ nhầm.** README gọi bản `topo_v51_bal_dl` là "FedHEP v5". Trong code, `topo_v5` là một candidate khác, có nhiều lever hơn. Tài liệu này dùng ID trong code.

## 2. Một vòng FL

Điểm vào là [`run_round`](../../src/core/hierarchical_ensemble_engine.py#L574).

| Bước | Việc xảy ra | Code |
|---|---|---|
| 1. Chọn client | Lấy tất cả, hoặc lấy mẫu theo `participation_fraction` | [L188](../../src/core/hierarchical_ensemble_engine.py#L188) |
| 2. Chụp reference | Lưu `root_reference` và `parent_references` trước khi train | [L579](../../src/core/hierarchical_ensemble_engine.py#L579) |
| 3. Distribute | Gửi `server_weights` và Parent head của cluster | [L196](../../src/core/hierarchical_ensemble_engine.py#L196) |
| 4. Local update | Train backbone và head, giải trọng số ensemble | [L240](../../src/core/hierarchical_ensemble_engine.py#L240), [`_update_hep`](../../src/core/updater.py#L1174) |
| 5. Hook pre-filter | Loại update có NaN/Inf hoặc client đã bị cấm | [L256](../../src/core/hierarchical_ensemble_engine.py#L256) |
| 6. Clustering | Có thể chia lại cluster, rồi bật/tắt Parent gate | [L312](../../src/core/hierarchical_ensemble_engine.py#L312) |
| 7. Aggregate cluster | Cập nhật từng cluster head, rồi momentum | [L453](../../src/core/hierarchical_ensemble_engine.py#L453) |
| 8. Aggregate global | Cập nhật `server_weights` | [L480](../../src/core/hierarchical_ensemble_engine.py#L480) |
| 9. Evaluate | Đo global accuracy và ensemble accuracy | [L504](../../src/core/hierarchical_ensemble_engine.py#L504) |

Hai điểm về thứ tự:

- **Clustering chạy sau local update nhưng trước aggregate.** Nếu client đổi cluster ở round này, nó đã train Parent head của cluster cũ, nhưng kết quả được aggregate vào cluster mới. Cluster ID được đọc lại ở [L619](../../src/core/hierarchical_ensemble_engine.py#L619), sau clustering.
- **Parent gate đổi `config.clients.enable_parent_head` cho toàn hệ thống** ([L296](../../src/core/hierarchical_ensemble_engine.py#L296)). Nó ảnh hưởng ngay tới evaluate của round này và tới training từ round sau. Đây không phải gate riêng từng client.

### 2.1 Distribute

Client nhận bản sao của `server_weights` ([L210](../../src/core/hierarchical_ensemble_engine.py#L210)). Parent head được cắt từ weights của cluster head tương ứng ([L214](../../src/core/hierarchical_ensemble_engine.py#L214)). Khi bắt đầu train, updater nạp đè Parent head của cluster và Local head mà client giữ từ lần trước ([updater L1179](../../src/core/updater.py#L1179)).

### 2.2 Local update ở v4 (CIFAR-100, 3 epoch)

1. **Stage 1, 3 epoch:** train backbone, Root, Parent và Local cùng lúc. Vì bật `hep_inline_cache_collab`, cả `max_steps` epoch đều là collaborative ([L1352](../../src/core/updater.py#L1352)).
2. Trong epoch cuối, feature `h` được lưu lại ngay trong forward pass ([L1402](../../src/core/updater.py#L1402)). Không cần chạy backbone thêm lần nữa.
3. **Stage 2, 1 epoch:** freeze backbone, chỉ train tiếp Local head trên feature đã cache ([L1556](../../src/core/updater.py#L1556)). Ở v4, loss của stage này vẫn nhân với `α_local` ([L1520](../../src/core/updater.py#L1520)).
4. Giải trọng số ensemble trên feature đã cache ([mục 4.4](#44-trọng-số-ensemble-exact-simplex)).

Loss của Stage 1 ([L1415–L1455](../../src/core/updater.py#L1415)):

```text
L = α_root · CE(z_root) + α_parent · CE(mask(z_parent)) + α_local · CE(mask(z_local))
```

**Điều kiện kích hoạt:** hai stage, cache và exact simplex chỉ chạy khi số class ≥ 50 và `max_steps ≥ 3` ([L1294](../../src/core/updater.py#L1294), [L1345](../../src/core/updater.py#L1345)). CIFAR-100 và FEMNIST (62 class) thỏa điều kiện. Với CIFAR-10, config v4 sẽ rơi về cách cập nhật alpha theo từng batch ([L1472](../../src/core/updater.py#L1472)). **[Suy luận]**

### 2.3 Aggregate

Khi không có defense, cả hai tầng dùng FedAvg theo số sample: `w = Σ (n_i / Σn) · w_i` ([aggregator L9](../../src/core/aggregator.py#L9)).

- **Global:** trung bình toàn bộ vector của mọi client được chấp nhận.
- **Cluster:** cũng trung bình toàn bộ vector, nhưng chỉ trên thành viên cluster. Trong nhánh shared backbone, phần duy nhất được đọc lại sau đó là Parent head ([L206](../../src/core/hierarchical_ensemble_engine.py#L206), [L1034](../../src/core/hierarchical_ensemble_engine.py#L1034)). Vì vậy **không có backbone riêng cho từng cluster**.

## 3. Ba head: học gì, upload gì, trộn thế nào

| | Root | Parent | Local |
|---|---|---|---|
| Loss ở v4 | CE trên đủ mọi class | CE có ACLM | CE có ACLM |
| Loss ở v5/v5.1 | Balanced Softmax hoặc FedRS | như v4 | như v4 |
| Gradient vào backbone ở v4 | có | có | có |
| Gradient vào backbone ở v5/v5.1 | có | có (trừ bản `decoupled`) | **không** |
| Trạng thái giữa các round | `server_weights` | weights của cluster | `local_head_state` của client |

**"Không upload Local" được mô phỏng như sau.** Trước khi trả về, updater ghi đè tọa độ của `fc2_local` trong vector upload bằng giá trị đầu round ([L1621](../../src/core/updater.py#L1621)). Delta ở các tọa độ đó bằng 0. Local head thật nằm riêng trong `local_head_state` ([L1628](../../src/core/updater.py#L1628)).

Các thứ khác không có trong vector upload: `ensemble_alpha`, `head_logit_scales` và feature adapter của v5. Lưu ý là simulator giữ mọi `ClientState` trong cùng process. Defense cũng đọc trực tiếp `active_mask` của client ([engine L252](../../src/core/hierarchical_ensemble_engine.py#L252)). Vậy nếu triển khai thật, **SCCF cần client tiết lộ tập class mà nó có**. **[Suy luận]**

### Inference

Với `hep_root_head_clustering=True` (v4 trở đi), mọi client dùng backbone global đã aggregate ([L1130](../../src/core/hierarchical_ensemble_engine.py#L1130)). Sau đó ([L1156–L1199](../../src/core/hierarchical_ensemble_engine.py#L1156)):

```text
z_ens = w_local · z_local/s_local + w_parent · z_parent/s_parent + w_root · z_root/s_root
```

`s_*` là độ lệch chuẩn của logits từng head, đo trên train data của client. Thứ tự chọn trọng số:

1. `r_skew ≥ 0.85` → dùng `(0, 0, 1)`, tức **chỉ Root** ([L1435](../../src/core/hierarchical_ensemble_engine.py#L1435)).
2. Nếu client bị stale, S-AFR giảm dần Local và Parent rồi dồn về Root ([L1428](../../src/core/hierarchical_ensemble_engine.py#L1428)).
3. Còn lại: dùng nghiệm exact simplex đã giải cho client ([L1164](../../src/core/hierarchical_ensemble_engine.py#L1164)).
4. Nếu Parent gate đang OFF, `w_parent = 0` và chuẩn hóa lại hai trọng số kia ([L1173](../../src/core/hierarchical_ensemble_engine.py#L1173)).

Hệ quả của quy tắc 1: với dữ liệu IID kiểu CIFAR-100 (10.000 train sample, 15 client), mô phỏng nhãn ngẫu nhiên 200 lần cho `r_skew` từ 0,96 trở lên **[Đã thử]**. Vì vậy ở regime IID, ensemble gần như chắc chắn không được dùng. **[Suy luận]**

**Open-set và closed-set.** Open-set lấy argmax trên mọi class; closed-set chỉ lấy argmax trên class client có trong train data. Cả hai đều được log ([L1202–L1212](../../src/core/hierarchical_ensemble_engine.py#L1202)). Trường `ensemble_test_accuracy` là closed-set theo mặc định, vì `active_class_inference_mask=True` ([config L187](../../src/config.py#L187)).

## 4. Các cơ chế chính

### 4.1 ACLM và active mask

`active_mask[c] = True` nếu client có ít nhất một train sample của class `c` ([L262](../../src/core/updater.py#L262)). ACLM đặt logit của class vắng mặt thành `-1e9` trước cross-entropy ([L1428](../../src/core/updater.py#L1428), [L1436](../../src/core/updater.py#L1436)). Xác suất của class đó về 0, nên gradient ở logit đó cũng về 0. Head không bị "phạt" vì những class client chưa từng thấy.

ACLM áp dụng cho Parent và Local, **không áp dụng cho Root ở v4**. Ở v4, `aclm_freq_gamma=0` nên Local không có class weight ([L1219](../../src/core/updater.py#L1219)). Ở v2, Local dùng weight tỉ lệ `1/√n_c`.

### 4.2 r_skew và trọng số loss

`r_skew` đo client có bao nhiêu class "hiệu dụng" ([loss.py L65](../../src/core/loss.py#L65)):

```text
H      = -Σ p_c log p_c
r_skew = clip( (exp(H) - 1) / (C_eff - 1), 0, 1 )
C_eff  = C · exp(-C / (2N))     khi C ≥ 20 (mẫu số bị chặn trong [1, C-1])
C_eff  = C                      khi C < 20
```

`0` nghĩa là chỉ có một class; `1` nghĩa là gần IID. Tên dễ gây nhầm: **r_skew càng cao thì càng ít skew**.

Từ `R = r_skew`, code tính trọng số loss ([loss.py L100](../../src/core/loss.py#L100)), với `|Y_i|` là số class client có:

```text
a  = max(1/(2K), |Y_i|/C)
λ_root = a + (1-a)R²      λ_parent = 2R(1-R)      λ_local = (1-R)²
α_h = λ_h / Σλ
```

Ví dụ với `C=100`, `K=3`. `R` và `|Y_i|` được chọn để minh họa, không lấy từ thí nghiệm. **[Đã thử]**

| R | Số class | α_root | α_parent | α_local |
|---:|---:|---:|---:|---:|
| 0,0 | 1 | 0,143 | 0,000 | 0,857 |
| 0,3 | 40 | 0,333 | 0,308 | 0,359 |
| 0,5 | 70 | 0,508 | 0,328 | 0,164 |
| 0,9 | 99 | 0,840 | 0,152 | 0,008 |

Khi Parent gate OFF ở v4, phần `α_parent` được cộng vào Root ([updater L1262](../../src/core/updater.py#L1262)).

### 4.3 Lever của v5 trên Root và Local

**Balanced Softmax cho Root.** Lúc train, cộng log số sample của từng class vào logits ([L1330](../../src/core/updater.py#L1330), [L1417](../../src/core/updater.py#L1417)):

```text
z'_c = z_c + log(n_c)  nếu n_c > 0
z'_c = z_c - 1e9       nếu n_c = 0
```

Lúc inference không cộng offset này. Class vắng mặt bị đẩy về `-1e9`, nên ở v5 Root cũng không còn gradient từ class vắng mặt, giống tác dụng của ACLM.

**FedRS cho Root.** Nhân logit của class vắng mặt với `0.5` thay vì che hẳn ([L1336](../../src/core/updater.py#L1336)).

**Detach Local.** Local head nhận `h.detach()` ([L1405](../../src/core/updater.py#L1405)). Local vẫn học, nhưng loss của nó không còn sửa backbone chung.

**Các lever khác:**

- `feature adapter`: Local nhận `γ ⊙ h + β`, với `γ, β` là private ([L1565](../../src/core/updater.py#L1565)).
- `decoupled`: detach cả Parent và đặt trọng số loss của Root bằng 1 ([L1373](../../src/core/updater.py#L1373), [L1401](../../src/core/updater.py#L1401)).
- `post-agg calibration`: lúc evaluate, tính lại feature bằng backbone vừa aggregate, train một **bản sao tạm** của Local head trong 3 epoch, rồi giải lại simplex ([engine L824](../../src/core/hierarchical_ensemble_engine.py#L824)). Bản sao này không được lưu sang round sau.

### 4.4 Trọng số ensemble (exact simplex)

Sau Stage 2, client chia logits của mỗi head cho độ lệch chuẩn của nó, rồi giải ([solver L33](../../src/core/updater.py#L33)):

```text
min_w  NLL( w_local·L + w_parent·P + w_root·R , y )  +  KL( w || π )
với    w ≥ 0, Σw = 1,   π = [α_local, α_parent, α_root] ở mục 4.2
```

Solver chạy 8 bước Newton trên biến softmax. Trên một bài toán nhỏ, nghiệm khớp với `scipy.optimize` trên đúng objective này tới khoảng 7 chữ số **[Đã thử]**.

- `L` đến từ Local head vừa train. `P` và `R` đến từ Parent và Root **lúc đầu round**, trước local update (`hep_server_anchored_alpha`, [L1185](../../src/core/updater.py#L1185), [L1567](../../src/core/updater.py#L1567)). Như vậy trọng số không bị thiên về Root/Parent vừa overfit trên client.
- Dữ liệu để giải là chính train data của client, không có validation set riêng.
- Trọng số được giải trước aggregate nhưng dùng sau aggregate, nên có độ lệch. Post-agg calibration nhằm giảm độ lệch này. **[Suy luận]**

### 4.5 Root-head clustering

Tín hiệu clustering của v4 là delta của **Root head**, không phải toàn model ([engine L269](../../src/core/hierarchical_ensemble_engine.py#L269)). Server giữ EMA với hệ số `cp = min(0.5, m/N)`, trong đó `m` là số client tham gia:

```text
d_i ← (1-cp)·d_i + cp·Δroot_i
```

Sau đó tính cosine distance và chạy `AgglomerativeClustering(linkage="average")` ([L348–L367](../../src/core/hierarchical_ensemble_engine.py#L348)). Mọi client có Root delta để so sánh, kể cả khi chúng đang thuộc các cluster khác nhau.

Lịch chia lại ([L338](../../src/core/hierarchical_ensemble_engine.py#L338)):

- Full participation: round 1 và mỗi `num_rounds // K` round. Với 25 round, K=3: **round 1, 8, 16, 24**.
- Partial participation: round 1 và mỗi `round(N/m)` round.

### 4.6 Hungarian recluster

Thuật toán clustering trả về nhãn tùy ý: nhóm cũ số 0 có thể thành nhóm mới số 2. Nếu không sửa, client sẽ nhận nhầm Parent head. Code đếm số client chung giữa mỗi cặp cluster mới–cũ, rồi dùng Hungarian matching để chọn cách đặt lại ID sao cho tổng số client chung lớn nhất ([L684](../../src/core/hierarchical_ensemble_engine.py#L684)).

Hungarian **chỉ đổi tên cluster, không đổi thành viên**. Nó không chạy ở round 1 vì chưa có nhãn cũ ([L354](../../src/core/hierarchical_ensemble_engine.py#L354)). `cluster churn` là tỉ lệ client đổi ID sau bước này.

### 4.7 LOO parent gate

Câu hỏi của gate: "Các client trong cùng cluster có thật sự giống nhau hơn so với cluster khác không?" Với `u_i` là tín hiệu Root delta đã chuẩn hóa ([L703](../../src/core/hierarchical_ensemble_engine.py#L703)):

```text
own_i   = cos(u_i, tổng của cluster mình SAU KHI bỏ client i)     (0 nếu cluster có 1 client)
other_i = max cos(u_i, centroid của cluster khác)
gap     = mean_i(own_i - other_i)
Parent ON  nếu  gap > 0
```

Leave-one-out là bắt buộc: nếu giữ client `i` trong centroid của chính nó, `own_i` bị thổi phồng. Gate chỉ được tính lại khi recluster.

**Lưu ý khi đọc ablation:** `topo_v4_no_loo_gate` vẫn giữ `parent_gate_min_gap=0.0`. Nó chuyển sang gate cũ, không leave-one-out ([L302](../../src/core/hierarchical_ensemble_engine.py#L302)), chứ **không bỏ gate**.

### 4.8 Cluster momentum

Code ở [L770](../../src/core/hierarchical_ensemble_engine.py#L770). Với `cluster_momentum_beta=-1` (v4 trở đi):

```text
β = 1 - n_active/n_k
w_cluster ← β · w_cũ + (1-β) · w_mới
```

`n_active` là số thành viên được chấp nhận ở round này, `n_k` là tổng số thành viên. Nếu chỉ 2/10 thành viên tham gia thì cluster chỉ dịch 20%.

Khi full participation và không ai bị loại, `β = 0`, nên momentum **không có tác dụng**. S-AFR cũng không kích hoạt vì không có client stale. Benchmark CIFAR-100 trong master JSON (15 client) nhiều khả năng thuộc trường hợp này, vì config tạo ra không đổi `participation_fraction=1.0`. **[Suy luận]**

Ở v2, `beta=0.0` không có nghĩa là tắt: code chuyển sang công thức phương sai, chặn trong `[0.10, 0.90]` ([L782](../../src/core/hierarchical_ensemble_engine.py#L782)). Comment ở [config L220](../../src/config.py#L220) nói `0.0` là tắt momentum, điều này không khớp với code.

### 4.9 Defense: SCCF và temporal trust

Defense chỉ bật ở bản `*_defended`. `topo_v4`, `topo_v5*`, `topo_v51*` đều có `defense_mode="none"`, và **chưa có config `v5` defended** trong [experiment_configs.py](../../src/baselines/experiment_configs.py#L210). Khi bật qua baseline factory, `UnifiedDefendedEngine` gắn `MultiTierDefenseHook` vào cùng `run_round` ([factory L148](../../src/baselines/factory.py#L148)).

Engine gọi hook ở năm điểm ([defense_hooks.py L80](../../src/core/defense_hooks.py#L80)): pre-filter, clustering signals, aggregate cluster, aggregate global, metrics. Nếu hàm aggregate trả `None`, engine dùng cách aggregate mặc định.

**SCCF** ([aggregator L93](../../src/core/aggregator.py#L93)), chạy ở cả cluster và global:

1. Norm bounding: co mỗi delta về tối đa `k · Q1(norms)` ([L190](../../src/core/aggregator.py#L190)). `k=2` ở cluster, `k=3` ở global.
2. Lấy weight của **Root head**, chỉ giữ hàng của class mà client có.
3. Tính cosine giữa client và centroid chung, trong đúng subspace đó.
4. `τ = softmax(cos / T)`. Temperature gốc là 0,5; code dùng 0,45 nếu phương sai cosine > 0,05, ngược lại 0,525 ([L165](../../src/core/aggregator.py#L165)).
5. Update mới là `Σ τ_i Δ_i`. Một `τ_i` nhân với toàn bộ vector, gồm cả backbone. BatchNorm buffer thì lấy median.

Các chi tiết đáng nhớ:

- Nếu norm của centroid < 0,2 thì mọi client được trust đều nhau ([L139](../../src/core/aggregator.py#L139)).
- Hard rejection (`cos < -0.1`) bật ở global, tắt ở cluster.
- Khi defense bật, trọng số theo số sample của FedAvg không còn được dùng.

**Temporal trust** ([hooks.py L89](../../src/defense/hooks.py#L89)):

```text
T_i ← 0.85 · T_i + 0.15 · min(1, n · τ_i)      T_i ban đầu = 1
T_i < 0.25  →  is_confirmed_malicious = True
```

`n` là số client sạch trong lần aggregate đó. Cluster và global dùng **chung một** `T_i`, nên một client được cập nhật tới hai lần mỗi round. Trong trường hợp xấu nhất (`τ=0` mọi lần), cần 9 lần cập nhật để xuống dưới 0,25 (`0.85⁸ ≈ 0.272`, `0.85⁹ ≈ 0.232`), tức sớm nhất là round 5 nếu tham gia đủ. **[Đã thử phần số; số round là suy luận]**

**Lệnh cấm là vĩnh viễn.** Cờ được copy theo state ([interfaces L58](../../src/core/interfaces.py#L58)) và được lưu vào checkpoint ([base_engine L332](../../src/core/base_engine.py#L332)). Không có dòng nào trong `src/` gỡ cờ này. Client bị cấm không được vào aggregate, nên `T_i` cũng không còn được cập nhật để hồi phục. NaN/Inf dẫn tới lệnh cấm ngay lập tức ([hooks.py L141](../../src/defense/hooks.py#L141)). Hệ quả: một client lành tính bị cấm nhầm không có đường quay lại.

**Hai defended engine khác nhau.** [builder.py L45](../../src/experiments/builder.py#L45) dùng `DefendedEnsembleEngine`, có `run_round` riêng và không gọi `_update_clustering`. Nếu chạy config defended qua đường này, các cơ chế clustering của v4 sẽ không chạy. Nên kiểm tra engine nào được tạo trước khi so kết quả.

## 5. Khác biệt giữa các phiên bản

### 5.1 v2 là bản nào?

- **Đã xác định trong code:** `topo` được gắn nhãn "FedHEP v2" ở [aggregate_paper_v4_results.py L60](../../scripts/aggregate_paper_v4_results.py#L60). Comment ở [config L141](../../src/config.py#L141) nói các flag mặc định là hành vi v2. Cột v2 bên dưới theo nguồn này.
- **Chưa xác định:** `topo` hiện tại có đúng là code đã sinh ra số `submitted_paper_fedhep_s42` hay không. JSON không ghi commit hay method ID cho số đó.

### 5.2 Từ v2 sang v4

Nguồn: [mặc định của `ClientConfig`](../../src/config.py#L139) và [`_TOPO_V4_BASE_PARAMS`](../../src/baselines/experiment_configs.py#L56).

| Lever | v2 (`topo`) | v4 (`topo_v4`) |
|---|---|---|
| `ensemble_distillation` | True (λ=0,15) | False |
| `hep_exclude_local_upload` | False | True |
| `hep_slim_state` | False | True |
| Stage 2 | chạy lại backbone đã freeze | dùng feature cache (`hep_cached_spec`, `hep_inline_cache_collab`) |
| `hep_cache_bn_eval` | True | False |
| `aclm_freq_gamma` | 0,5 | 0 |
| `hep_norm_blend_logits` | False | True |
| Trọng số ensemble | heuristic theo batch, rồi entropy/loss lúc eval | exact simplex + KL prior |
| `hep_server_anchored_alpha` | False | True |
| Tín hiệu clustering | delta toàn model, random projection 256 chiều, k-means | EMA của Root delta, agglomerative |
| `hep_hungarian_recluster` | False | True |
| Parent gate | không có (`None`) | LOO, gap > 0 |
| S-AFR | tắt | bật, fade theo tần suất tham gia |
| `cluster_momentum_beta` | 0,0 (công thức phương sai) | -1 (theo tỉ lệ tham gia) |

### 5.3 Từ v4 sang v5 và v5.1

Mọi bản dưới đây kế thừa toàn bộ v4 ([experiment_configs.py L350–L515](../../src/baselines/experiment_configs.py#L350)). Ô "–" nghĩa là giữ như v4.

| ID | Root loss | Detach Local | Stage 2 | Local WD | Adapter | Detach Parent + Root weight = 1 | Post-agg calibration |
|---|---|---|---|---|---|---|---|
| `topo_v4` | CE | không | 1 epoch × α_local | 1e-4 | không | không | không |
| `topo_v5` | Balanced | có | 3 epoch, không scale | 5e-4 | có | – | – |
| `topo_v5_rs` | FedRS 0,5 | có | 3 epoch, không scale | 5e-4 | có | – | – |
| `topo_v5_cal` | Balanced | có | 3 epoch, không scale | 5e-4 | có | – | 3 epoch |
| **`topo_v51_bal_dl`** | Balanced | có | – | – | – | – | – |
| `topo_v51_rs_dl` | FedRS 0,5 | có | – | – | – | – | – |
| `topo_v51_bal_decoupled` | Balanced | có | – | – | – | có | – |
| `topo_v51_rs_decoupled` | FedRS 0,5 | có | – | – | – | có | – |
| **`topo_v51_bal_dl_cal`** | Balanced | có | – | – | – | – | 3 epoch |
| `topo_v51_rs_dl_cal` | FedRS 0,5 | có | – | – | – | – | 3 epoch |
| `topo_v51_bal_cal` | Balanced | có | – | – | – | có | 3 epoch |
| `topo_v51_rs_cal` | FedRS 0,5 | có | – | – | – | có | 3 epoch |

Nói ngắn gọn: **v5.1 `bal_dl` = v4 + Balanced Softmax cho Root + detach Local**. Nó bỏ adapter, Stage 2 kéo dài và weight decay riêng của v5.

"3 epoch" của Stage 2 gồm 1 epoch cơ bản cộng `cached_head_epochs=2` ([updater L1558](../../src/core/updater.py#L1558)).

## 6. Kết quả

Nguồn duy nhất: [fedhep_v5_master.json](../../results/v5_development/tables/fedhep_v5_master.json). CIFAR-100, ResNet-9, 15 client, 25 round, 3 local step. Đơn vị %, open-set.

### 6.1 Ba seed (42, 123, 7), key `cifar100_v5_3seed`

| Method | IID | Mild | Moderate | Severe | Extreme | Mean ± std | Bottom-10% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `topo_v4` | 38,24 | 42,63 | 46,32 | 58,56 | 62,98 | 49,75 ± 0,13 | 40,84 |
| `topo_v51_bal_dl` | 38,36 | 42,21 | 47,12 | 58,79 | 64,09 | 50,11 ± 0,36 | 41,11 |
| `topo_v51_rs_dl` | 38,55 | 42,98 | 46,28 | 58,21 | 63,47 | 49,90 ± 0,62 | 40,72 |
| `topo_v51_bal_dl_cal` | 38,79 | 42,52 | 46,08 | 59,03 | 64,36 | 50,16 ± 0,69 | 41,07 |
| `topo_v51_rs_dl_cal` | 37,93 | 42,12 | 46,05 | 58,67 | 64,02 | 49,76 ± 0,26 | 40,72 |

### 6.2 Chênh lệch ghép cặp so với v4, key `cifar100_v51_paired_deltas_vs_v4`

| Method | Seed 42 | Seed 123 | Seed 7 | Mean ± std (pp) | Số ô thắng |
|---|---:|---:|---:|---:|---:|
| `topo_v51_bal_dl` | +0,70 | −0,06 | +0,46 | +0,37 ± 0,32 | 11/15 |
| `topo_v51_rs_dl` | +1,11 | −0,39 | −0,26 | +0,15 ± 0,68 | 5/15 |
| `topo_v51_bal_dl_cal` | +1,40 | −0,31 | +0,14 | +0,41 ± 0,72 | 10/15 |
| `topo_v51_rs_dl_cal` | +0,45 | −0,21 | −0,21 | +0,01 ± 0,31 | 7/15 |

Mức tăng từ v4 lên v5.1 nhỏ, và cả bốn bản đều âm ở seed 123. Ba seed chưa đủ để nói chắc v5.1 tốt hơn v4.

### 6.3 Baseline, chỉ seed 42, key `cifar100_s42_baseline_anchors`

| Method | Mean | Bottom-10% | Global |
|---|---:|---:|---:|
| FedBABU | 50,79 | 40,31 | 1,03 |
| `topo_v4` | 50,13 | 40,98 | 37,64 |
| FedAvg-FT | 47,77 | 38,93 | 34,13 |
| FedRoD | 47,05 | 37,74 | 36,49 |
| Ditto | 45,55 | 36,37 | 35,89 |
| FedRS | 35,84 | 27,69 | 35,84 |
| FedAvg | 34,43 | 25,38 | 34,43 |
| FedRep | 34,40 | 25,74 | 1,03 |
| IFCA | 31,93 | 22,05 | 23,71 |

Bản submitted paper ở seed 42: mean 44,48; bottom-10% 34,89 (`metadata.submitted_paper_fedhep_s42`).

### 6.4 Screening lever, chỉ seed 42, key `cifar100_s42_lever_screen`

Bảng rút gọn; JSON còn năm biến thể v5.1 khác.

| Method | Mean | Method | Mean |
|---|---:|---|---:|
| `topo_v4` | 49,64 | `topo_v5` | 50,60 |
| `topo_v4_bal_root` | 50,65 | `topo_v5_rs` | 50,23 |
| `topo_v4_rs_root` | 50,76 | `topo_v5_cal` | 50,93 |
| `topo_v4_detach_local` | 49,62 | `topo_v51_bal_dl` | 50,34 |
| `topo_v4_feat_adapter` | 49,46 | `topo_v51_bal_dl_cal` | 51,04 |
| `topo_v4_post_cal` | 50,30 | `topo_v51_bal_decoupled` | 48,61 |

Ba cảnh báo khi trích số:

- Cùng `topo_v4`, seed 42, JSON có hai giá trị: 50,13 (anchor) và 49,64 (screen). Chênh 0,49 pp, lớn hơn mức tăng trung bình của v5.1. JSON không giải thích lý do.
- Baseline chỉ có một seed. Đặt số này cạnh mean ba seed của v5.1 không phải so sánh ghép cặp. Riêng seed 42, FedBABU (50,79) cao hơn `bal_dl` (50,34) và thấp hơn `bal_dl_cal` (51,04).
- Các bảng này đều không có attack. JSON không chứa kết quả defense nào.

## 7. Code khác paper ở đâu

So với [methodology.tex](../../paper/sections/methodology.tex):

| Chủ đề | Paper | Code v4/v5 |
|---|---|---|
| Tín hiệu clustering | sketch 256 chiều của Parent delta, spherical k-means | Root delta đầy đủ, agglomerative |
| Temperature của ensemble | cố định 1,0 / 0,8 / 0,5 | chia cho std của từng head |
| Temporal trust | β = 0,8, ngưỡng 0,2 trong methodology; 0,85 và 0,25 trong [experiments.tex](../../paper/sections/experiments.tex#L80) | 0,85 và 0,25 |
| Norm bounding | áp dụng cho backbone | áp dụng cho toàn bộ tham số, trừ BatchNorm buffer |
| `r_skew` | mẫu số `C - 1` | mẫu số hiệu chỉnh theo số sample khi C ≥ 20 |

Từ v4, server nhận Root delta thật để clustering. Lập luận privacy dựa trên random projection của paper vì vậy không áp dụng trực tiếp cho đường clustering này. **[Suy luận]**

## 8. Điều chưa kiểm tra

- Chưa chạy lại training, nên chưa xác nhận các số trong JSON có tái lập được hay không.
- Chưa đo tỉ lệ client thực sự đi qua từng nhánh: `r_skew ≥ 0.85`, gate ON/OFF, S-AFR.
- Chưa xác định commit sinh ra số của bản paper.
- **Delta của Parent trong defense.** Với `hep_slim_state=True`, hook cluster dùng `root_reference` làm mốc ([hooks.py L177](../../src/defense/hooks.py#L177)), trong khi client bắt đầu từ Parent head của cluster. Ở tọa độ Parent, delta vì vậy gồm cả khoảng cách giữa Parent của cluster và Parent trong `server_weights`. Điều này có thể ảnh hưởng tới norm bounding; mức độ chưa được đo. **[Suy luận]**
