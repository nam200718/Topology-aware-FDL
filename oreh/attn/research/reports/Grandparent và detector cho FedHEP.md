# Giữ ba tầng, thử detector trước generator

**Không nên thêm grandparent (GP) để chống Byzantine, và chỉ nên thử GP cho accuracy qua một phép kiểm offline rẻ; neural detector đáng làm hơn, nhưng phải thắng logistic regression trước khi được dùng attention.** Với 20 client chia 4 parent, GP có bỏ phiếu làm số attacker tối thiểu đủ phá hệ thống giảm từ 6 xuống 3 (suy luận đếm của nhóm ghi chú), và pilot của dự án khớp với điều đó: các lần sụp đổ lớn chỉ xuất hiện khi một parent bị chiếm đa số. Về accuracy, nghiên cứu độ sâu gần nhất cho thấy tầng cluster thứ hai và thứ ba cộng lại chỉ đáng 0,8 hoặc 1,8 điểm, ở 50 client và trên dữ liệu được dựng sẵn nhiều tầng. Về detector, ý tưởng "attention giữa các client, train offline trên attack mô phỏng, đóng băng" đã có từ AAA (2021), kể cả một phép chuyển CIFAR-10 sang CIFAR-100. Phần còn đáng đo là feature quan hệ, xác suất riêng cho từng client, calibration, và attack được tối ưu như ALIE hay Min-Max. Cách dùng xác suất nên thử trước là trọng số $(1-p)$ kèm clipping và một ngưỡng cắt tức thời; saturating counter chỉ là lớp nhớ phụ. Generator chỉ nên thêm khi detector đã tốt trên attack quen, yếu trên họ attack lạ, và randomised formula attacks đã được thử mà chưa đủ.

**Cách đọc nhãn.** Nhãn cho biết ghi chú đã đọc nguồn sâu tới đâu: [full] là toàn văn hoặc phần phương pháp và kết quả; [part] là một số mục liên quan; [page-summary] là số lấy qua công cụ tóm tắt trang, phải đối chiếu lại trước khi đưa vào paper; [abstract] và [snippet] là chỉ đọc abstract hoặc trích đoạn tìm kiếm. **[Suy luận]** là tính toán hoặc lập luận của nhóm ghi chú, không phải kết quả đã công bố. **[Tính thêm]** là phép tính của báo cáo này. **[Local]** là file trong repo. "Điểm" luôn là điểm phần trăm.

## Phần 1. Grandparent: bỏ vai trò bỏ phiếu, chỉ kiểm tra rẻ cho accuracy

### Khuyến nghị cho từng mục tiêu

| Mục tiêu | Khuyến nghị | Độ chắc chắn |
|---|---|---|
| Chống Byzantine, GP làm robust aggregation trên 2 parent | **Không làm** | Cao: suy luận đếm và pilot cùng hướng |
| Chống Byzantine, GP không bỏ phiếu, chỉ giới hạn lan truyền | **Chỉ làm nếu** nó thắng phương án đơn giản "fallback về root" | Thấp: chưa thấy nguồn đo trực tiếp |
| Accuracy non-IID, Dirichlet thông thường | **Chỉ làm nếu** phép thử offline (Step 0) dương tính | Trung bình; kỳ vọng từ 0 đến khoảng 1 điểm |
| Accuracy khi client có hai thang nhóm lồng nhau thật | Thử như positive control | Trung bình |
| GP chỉ lấy trung bình có trọng số theo số mẫu | **Không làm** cho accuracy | Cao: đồng nhất thức đại số |

Setup khả thi nhất là **GP dạng residual head khởi tạo bằng 0**, train sau khi đóng băng backbone và Root, và mỗi client chỉ nhận nó khi validation tốt lên. Trước khi train, hãy thử bản không cần train: kéo Parent head về phía trung bình của nhóm parent.

### Vì sao GP chỉ lấy trung bình không thay đổi gì

Nếu mọi tầng aggregate ở mỗi round với trọng số theo số mẫu $n$, tầng giữa tự triệt tiêu:

$$W_{root}=\sum_{g}\frac{n_g}{n}\Big(\sum_{k\in g}\frac{n_k}{n_g}W_k\Big)=\sum_k \frac{n_k}{n}W_k$$

Đồng nhất thức này chỉ vỡ khi các tầng aggregate ở tần suất khác nhau, dùng luật phi tuyến, hoặc giữ tham số hay trạng thái riêng. Tần suất khác nhau chủ yếu đổi accuracy lấy communication: phân tích Hierarchical SGD cho thấy hội tụ của hệ phân cấp bị kẹp giữa averaging phẳng thường xuyên và averaging phẳng thưa ([Wang et al., AAAI 2022](https://arxiv.org/pdf/2010.12998v3)) [part]. Vì vậy **muốn tăng accuracy, GP phải sở hữu tham số hoặc trạng thái riêng**.

Pilot hiện có đã vô tình kiểm chứng điều này. Với 20 client, 4 parent, 30 round, α = 0,5, bản có GP đạt 37,63/35,80/35,83 còn FedHEP đạt 37,93/36,13/36,13, lệch trung bình −0,31 điểm [Local: `oreh/output/results_grandparent/defense_study_runs/part2`]. Hai arm này giống nhau về đại số, nên **khoảng 0,3 điểm là noise floor**, không phải hiệu ứng của độ sâu [Suy luận]. Pilot cũng xếp parent bằng hoán vị ngẫu nhiên, nên không trả lời được câu hỏi accuracy.

### Những gì đã công bố rất gần với GP cho accuracy

FeMAM là bài gần nhất: CIFAR-100, ResNet-9, 50 client, tới 5 level, dự đoán là tổng output của các level. Bài này **đã nêu sẵn phương án một feature extractor chung với head nhẹ cho từng level**, nhưng nói rõ là không dùng nó trong thí nghiệm ([FeMAM](https://arxiv.org/pdf/2405.16472)) [full]. Do đó "một head cho mỗi tầng trên shared backbone" không thể được trình bày như ý tưởng mới; nó là phép đánh giá một gợi ý của FeMAM.

| Paper | Gần ở điểm nào | Khác FedHEP + GP | Kết quả cần nhớ |
|---|---|---|---|
| [FeMAM, 2024, v2 2026](https://arxiv.org/pdf/2405.16472) [full] | Nhiều level cluster, CIFAR-100, ResNet-9, có nêu shared extractor | Thí nghiệm dùng model riêng cho mỗi level; cluster không cần lồng nhau | Dirichlet 0,1: 61,96 so với 60,10 của baseline tốt nhất |
| [HiLoRA, CVPR 2026](https://arxiv.org/pdf/2603.02785) [full] | Một backbone, module nhẹ cho root/cluster/leaf | 3 tầng, LoRA trên ViT pretrained | Thêm phạt orthogonality: 92,8 lên 94,1 trên CIFAR-100 |
| [FedTreeLoRA, ICML 2026](https://arxiv.org/html/2603.13282) [full] | Cây client, 20 client | Bài toán ngôn ngữ; cây gắn với network layer | 92,36 so với 91,19 của flat clustering |
| [DemLearn, 2020](https://arxiv.org/pdf/2007.03278v2) [part] | Cây lồng nhau, 4 generalized level | Model đầy đủ ở mỗi nút | Đổi một chút accuracy riêng lấy generalization |
| [Fed-BAC, 2026](https://arxiv.org/html/2605.11815) [part] | Global cộng cluster output | Chỉ 2 model | 73,71 so với 57,53 của HierFAVG: lợi ích đến từ tham số của cluster |
| [FedCAM, NeurIPS 2023](https://neurips.cc/virtual/2023/poster/72950) [abstract] | Global và cluster khớp residual của nhau | Chỉ 2 model | Ý tưởng gốc của FeMAM |

Độ sâu có lợi ích giảm nhanh. Đọc bằng mắt từ hình của FeMAM (Tiny ImageNet), accuracy xấp xỉ 25, 55, 58, 59 và 60,5 khi số level tăng từ 1 đến 5. Bảng ablation ở v1 có lỗi nội tại: đi từ 1 lên 3 cluster level cho 60,04 lên 61,86, tức 1,82 điểm, nhưng bảng in 0,82 ([ar5iv v1, Table 2](https://ar5iv.labs.arxiv.org/html/2405.16472)) [full]. v2 đã bỏ bảng này, nên **chỉ được nói "0,8 hoặc 1,8 điểm cho hai level thêm"**. Khi dữ liệu chỉ có một tầng cluster thật, 34 trên 50 client chỉ giữ 2 model ([FeMAM v2](https://arxiv.org/pdf/2405.16472)) [full].

### Khi nào GP có cơ hội, và vì sao 15-20 client là khó

Một tầng giữa giảm variance nhờ gộp dữ liệu nhưng thêm bias nếu gộp sai nhóm. Đây là trade-off trong lý thuyết clustering của [Mansour et al.](https://arxiv.org/pdf/2002.10619) [part]. GP chỉ có ích nếu tồn tại khác biệt thật ở thang "nhóm của các parent". Dirichlet chuẩn lấy phân phối nhãn của mỗi client độc lập, nên không tạo sẵn super-cluster; lợi ích kỳ vọng ở đó gần 0 [Suy luận].

Số client cũng là rào cản. Với 15 client và K = 3, GP chỉ có thể là "hai parent cộng một parent lẻ", gần như bản sao của Root hoặc Parent. Cần khoảng 4-6 parent, khi đó mỗi parent còn 3-5 client [Suy luận]. FedTreeLoRA cho thấy chia quá nhỏ có hại: 8 cluster cho 20 client đạt 90,74, kém 4 cluster đạt 91,45 ([Table 4](https://arxiv.org/html/2603.13282)) [full].

### Cơ chế đề xuất cho accuracy

**Bản A, không cần train.** Server kéo mỗi Parent head về phía trung bình của nhóm parent chứa nó:

$$W_g=\frac{\sum_{k\in g} n_k W_{p,k}}{\sum_{k\in g} n_k},\qquad W_{p,k}\leftarrow(1-\rho)W_{p,k}+\rho W_g$$

Bản này thoát khỏi đồng nhất thức ở trên vì nó thay đổi thứ client nhận về. Rủi ro là nó chỉ tương đương việc chọn lại K.

**Bản B, residual head.** Gọi $h$ là feature 512 chiều, $g(i)$ là super-cluster của client $i$, và $m_i\in\{0,1\}$ là quyết định nhận hay không:

$$z_r'=W_r^\top h+m_i\,\Delta W_{g(i)}^\top h,\qquad \Delta W_g^{(0)}=0,\qquad \min_{\Delta W_g}\ \mathrm{CE}\big(y,\,(W_r+\Delta W_g)^\top h\big)$$

Backbone và $W_r$ bị đóng băng khi train $\Delta W_g$. Đặt $m_i=1$ chỉ khi validation loss của client giảm. Cơ chế này mượn từ FeMAM: khớp residual của tầng trên, rồi chỉ nhận level nếu validation error giảm. Chi phí khoảng 51 nghìn trọng số, bằng một head; bản low-rank với rank 8 còn khoảng 4,9 nghìn [Suy luận]. Tránh bản "head thứ tư đầy đủ trong ensemble" ở lần thử đầu, vì nó lấy bớt loss weight của ba head kia và làm lẫn hiệu ứng độ sâu với hiệu ứng trọng số.

### Vì sao GP bỏ phiếu làm robustness yếu đi

Luật kiểu median với $b$ đầu vào bằng trọng số bị phá khi $\lceil b/2\rceil$ đầu vào bị chiếm. Số attacker tối thiểu để phá cả cây là tích của các số này qua từng tầng. Tích đó không bao giờ vượt $\lceil n/2\rceil$ của hệ phẳng [Suy luận]. Thống kê học có kết quả tương tự cho median của median: thêm tầng làm giảm breakdown point ([Labo, 2024](https://arxiv.org/html/2409.09528), Mục 1.1; ghi chú không ghi nhãn truy cập).

| Topology | Số attacker ít nhất đủ phá | Cách tính |
|---|---|---|
| Phẳng, 20 client | 10 (50%) | $\lceil 20/2\rceil$ |
| 3 tầng, 4 parent × 5 client | **6 (30%)** | 3 × 2 |
| 4 tầng, thêm 2 GP | **3 (15%)** | 3 × 1 × 1 |

Số 1 trong dòng cuối là gốc của vấn đề. **Geometric median của hai điểm không có đa số để dựa vào**: nếu trọng số bằng nhau, mọi điểm trên đoạn nối đều tối ưu; nếu lệch, bên nặng hơn thắng. Trong code pilot, năm bước Weiszfeld với tỉ lệ mass $r$ cho parent nặng hơn trọng số $r^6/(1+r^6)$, tức 92% khi $r=1,5$. Parent bị chiếm bởi các update giống hệt nhau có dispersion thấp, nên còn được thêm mass [Suy luận].

Pilot phù hợp với lời giải thích này. Bảng dưới so 4 tầng với 3 tầng qua 6 attack; vị trí attacker được dựng lại từ code seeding chứ không đọc từ log.

| Nhóm job | Chênh macro accuracy trung bình |
|---|---|
| Không parent nào có ≥3 attacker (3 placement) | −0,8 / +0,4 / −0,3 |
| Có parent bị chiếm (3 placement) | **−12,0 / −10,1 / −9,6** |

Chỉ có sáu placement từ ba seed, nên việc bị chiếm còn lẫn với seed và data split. Đây là bằng chứng ủng hộ mạnh, chưa phải thí nghiệm kiểm soát. Nếu đặt attacker ngẫu nhiên, xác suất có ít nhất một parent bị chiếm là 12,8% với 4 attacker và 51,0% với 6 [Suy luận]; attacker thật lại có thể chủ động dồn vào một cluster.

Nâng fan-out sửa được lỗi nhưng không tạo lợi thế. Mỗi GP cần ít nhất 3 parent để có đa số, nên cây đều nhỏ nhất có 27 client; ở 27 hay 45 client, cây 3 tầng cùng kích thước vẫn chịu được nhiều attacker hơn (10 so với 8, và 15 so với 12) [Suy luận].

### Paper chính về robustness trong hệ phân cấp

| Paper | Nội dung | Bài học và giới hạn |
|---|---|---|
| [Alqattan et al., 2024](https://arxiv.org/abs/2408.10752) [full] | So 2, 3, 4 level, 100 client, FedAvg ở mọi tầng | 4 level dễ bị backdoor nhất; độ sâu lẫn với số round train; không dùng robust rule |
| [FedAegis, 2022](https://par.nsf.gov/servlets/purl/10415032) [full] | Robust rule ở edge, average ở cloud | Chỉ tin cậy khi attacker không dồn vào một vài edge |
| [SHFL, 2024](https://arxiv.org/abs/2409.15067) [full] | Lọc ở edge, tối ưu trọng số ở cloud | Không thử malicious edge hay placement |
| [DARCS, 2025](https://arxiv.org/abs/2505.01186) [full] | So cosine chéo giữa các cluster ở tầng trên | Bỏ check này thì accuracy loss tăng khoảng 3 điểm; chỉ MNIST, preprint |
| [SHARE, 2021](https://arxiv.org/abs/2110.02940) [full] | Mean trong nhóm, robust rule ở trên | Khả năng chịu lỗi bị chia cho cluster size |
| [CARVY-FL, 2026](https://arxiv.org/abs/2608.28992) [part] | Mỗi nhóm một model, bỏ phiếu theo dự đoán | Nhóm client giống nhau rất hại cho bỏ phiếu chéo: 26,7% so với 90,2% |
| [SHIELD, TDSC 2024](https://doi.org/10.1109/TDSC.2024.3472869) [abstract] | Robust rule riêng cho hệ phân cấp | Đối thủ gần nhất; phải đọc toàn văn |

CARVY-FL chỉ ra một mâu thuẫn mục tiêu. Personalization muốn cluster đồng nhất; bỏ phiếu chéo giữa các cluster lại cần các cluster giống nhau. Trong FedHEP, "parent này khác các parent kia" vì thế là bằng chứng yếu về tấn công [Suy luận].

Vai trò duy nhất còn bảo vệ được cho GP là **containment**: parent bị nghi ngờ thì client của nó nhận model của GP thay vì model bị nhiễm. Cơ chế này đòi hỏi đổi downlink, vì pilot hiện trả về một backbone chung cho cả 20 client. Đối thủ đơn giản hơn là fallback thẳng về root, không cần GP.

### Thí nghiệm nhỏ nhất và điều kiện dừng

**Cho accuracy, Step 0 không train.** Dùng các Parent head cuối đã lưu; ghi chú chưa kiểm tra head có được lưu hay không, nếu không thì cần một run mỗi seed. Gom parent thành 2 super-cluster rồi quét $\rho$ của bản A trên validation. Với 4 parent chỉ có 3 cách ghép cặp, nên hãy dùng 6 parent hoặc thử cả 3 cách. Nếu ghép đúng không hơn ghép ngẫu nhiên, dừng.

**Step 1, chỉ khi Step 0 dương tính.** Dùng 20 client, parent theo similarity, 5 seed ghép cặp, trên Dirichlet α = 0,1, α = 0,5 và một structured skew hai tầng dựng từ superclass của CIFAR-100. Cần năm arm: FedHEP với flat K tốt nhất trong {2, 3, 4, 6}; thêm residual với super-cluster học được; cùng residual với super-cluster **ngẫu nhiên**; cùng residual dùng chung cho mọi client; và GP chỉ lấy trung bình để đo nhiễu. Đếm cả việc quét K, đây là tối đa 120 run, khoảng 6-10 GPU-giờ ở 167-306 giây mỗi run [Tính thêm]; chọn K trên validation, không trên test. Muốn nhỏ hơn, chạy α = 0,1 và structured skew trước.

**Cho robustness, Step 1 có kiểm soát placement.** Ghi chú đề xuất 20 client, 4 attacker, xếp (1,1,1,1) hoặc (3,1,0,0), với bốn arm: A là 3 tầng; B là 4 tầng hiện tại; C là GP không bỏ phiếu làm fallback; D là 3 tầng fallback về root. Ba attack (sign flip, delayed onset, ALIE) và 5 seed cho 120 run, cộng 20 run sạch. Vì B đã bị loại bằng lập luận, chỉ nên chạy nếu bạn thật sự muốn theo đuổi C hoặc viết một negative result về placement.

| | Tiếp tục nếu | Dừng nếu |
|---|---|---|
| **Accuracy** | Trên Dirichlet thường, super-cluster học được hơn cả flat K tốt nhất lẫn super-cluster ngẫu nhiên ≥1 điểm, cùng dấu ở ≥4/5 seed, bottom-10% không giảm | Học được xấp xỉ ngẫu nhiên (trong 0,5 điểm); hoặc chỉnh K là đủ; hoặc đa số client từ chối level; hoặc **thất bại cả trên structured skew** |
| **Robustness** | C hơn **D** ≥2 điểm trên client honest ngoài subtree bị tấn công, khoảng tin cậy 95% ghép cặp nằm trên 0 | C không hơn D; hoặc tốn >1 điểm khi sạch; hoặc C sụp ở chỗ D không sụp |
| **GP bỏ phiếu, fan-out 2** | Không có | **Dừng ngay**; thêm seed không sửa được |

Mọi ngưỡng trong bảng là đề xuất, không phải chuẩn đã công bố. "4/5 seed cùng dấu" là tiêu chí yếu: ngẫu nhiên thuần túy vẫn đạt 4/5 hoặc 5/5 seed dương với xác suất khoảng 19% [Tính thêm]. Nếu kết quả sát ngưỡng, hãy thêm seed trước khi kết luận. Nếu chỉ thắng trên structured skew, câu được phép viết là "GP giúp khi dữ liệu có hai thang nhóm lồng nhau", không phải "GP tăng accuracy non-IID".

## Phần 2. Detector: làm từng nấc, đo calibration, rồi mới tới generator

### Khuyến nghị

**Nên làm, theo từng cổng.** Bắt đầu bằng 21 run trên CIFAR-10. Chỉ tiến tới attention khi nó thắng DeepSet và logistic regression trên cùng feature. Hãy gọi detector là "một tổ hợp của các phần đã biết, được đánh giá khắt khe hơn", không gọi là mới. Đóng góp khả dĩ nhất là thực nghiệm: attention trên feature quan hệ có ích hay không khi dataset, họ attack và tỉ lệ attacker đều lạ, kèm báo cáo calibration.

### Đã công bố gì, và gần tới mức nào

**AAA (Wan và Chen, 2021) là bài gần nhất mà ghi chú đọc được.** Nó bắt đầu từ coordinate-wise median $q_0$, cho center này attend tới các client với $s_i=\cos(Q(q_t),K(x_i))$, rồi lấy $w_i=\mathrm{softmax}(c\,s_i)$ và đặt $w_i=0$ nếu $w_i<\varepsilon/n$. Model được train offline trên FL mô phỏng từ test set của server, rồi đóng băng ([AAA](https://arxiv.org/pdf/2102.05257)) [part]. Ba khác biệt so với thiết kế dự kiến: AAA nhận PCA của update thay vì feature quan hệ; nó cho center attend tới client chứ không phải client với client; và trọng số của nó là tương đối, cộng lại bằng 1, nên không thể nói "round này không có attacker".

Hai ghi chú lệch nhau về transfer. Ghi chú 04 viết rằng không thấy paper FL nào train detector ở dataset A rồi đóng băng ở dataset B. Ghi chú 03 lại ghi nhận **AAA train trên backdoor CIFAR-10 rồi test trên CIFAR-100**, kèm thử 100 client và trigger mới. Chi tiết ở ghi chú 03 đến từ việc đọc bài, nên báo cáo này theo ghi chú 03. Hệ quả: chính cặp CIFAR-10 sang CIFAR-100 đã có tiền lệ, và nó chỉ được thử với backdoor.

| Paper | Train và output | Khoảng cách tới thiết kế dự kiến |
|---|---|---|
| [AAA, 2021](https://arxiv.org/pdf/2102.05257) [part] | Attention offline; trọng số tương đối | Rất gần; không thử ALIE, IPM, Min-Max, Min-Sum; không có số đo calibration |
| [Quan et al., ICPR 2022](https://par.nsf.gov/servlets/purl/10411918) [part] | MLP supervised, server giữ 5% dữ liệu; nhãn benign/malicious | Gần về supervision; cùng dataset; "unseen" chỉ là trigger khác |
| [Li et al., 2020](https://arxiv.org/pdf/2002.00211) [part] | VAE offline; reconstruction error | Mỗi task một detector; chỉ attack dễ và backdoor |
| [G2uardFL, 2023](https://ar5iv.labs.arxiv.org/html/2306.04984) [page-summary] | Graph autoencoder trên thống kê client | Gần về feature; unsupervised; chỉ backdoor |
| [Meta-Stackelberg, 2024](https://arxiv.org/html/2410.17431v1) [part] | RL policy train trong simulator | **Cảnh báo transfer**, xem dưới |
| [FedGuard, 2025](https://arxiv.org/html/2508.00636v1) [page-summary] | 100 shadow model, SVM 2 feature | Cùng dataset |
| [Sibai, ICCV 2025](https://iccv.thecvf.com/virtual/2025/poster/2483) [abstract] | Shadow federation, Siamese meta-classifier | Có thể rất gần; **phải đọc tay** |
| [Luận văn Padua, 2025/26](https://thesis.unipd.it/handle/20.500.12608/109309) [snippet] | "Learnable inter-client attention" cho trust score | Có thể **gần nhất**; PDF bị chặn, phải đọc tay |
| [MNTD, S&P 2021](https://ar5iv.labs.arxiv.org/html/1910.03137) [page-summary] | 4.096 shadow model, ngoài FL | Số transfer tham chiếu |

Đóng băng có rủi ro thật. Policy RL của Meta-Stackelberg, khi không adapt online, chỉ đạt **0,1280** trên CIFAR-10 dưới IPM, trong khi adapt mà không pre-train đạt 0,3755 ([Table 6](https://arxiv.org/html/2410.17431v1)) [part]. Đó là policy điều khiển chứ không phải classifier, nên đây là cảnh báo, không phải dự báo. MNTD cho mức tham chiếu dễ chịu hơn: đổi dữ liệu train từ CIFAR-10 sang TinyImageNet làm AUC giảm từ 91,95% xuống 83,41% ở một loại attack và từ 95,45% xuống 93,78% ở loại kia, dù các class được chọn cho khớp ([MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137)) [page-summary].

### Công thức: từ weight update tới xác suất

Các bước dưới đây là thiết kế đề xuất [Suy luận], lắp từ những khối đã công bố. Ở round $t$, client $i$ gửi $\Delta_i=\theta_i-\theta_{global}$. Chỉ dùng backbone và Root head, vì Parent head khác nhau giữa các cluster; code thử nghiệm hiện tại cũng làm vậy [Local: `oreh/fedhep_plus/engine.py`].

**Bước 1, đổi update thành feature không phụ thuộc kích thước model.** Gọi $c=\mathrm{median}_j(\Delta_j)$ theo từng tọa độ và $g_{t-1}$ là global update trước:

| Feature | Công thức | Bắt được gì | Lỗ hổng đã biết |
|---|---|---|---|
| Hướng so với median | $1-\cos(\Delta_i,c)$ | Sign-flip | ALIE có thể gần mean hơn cả honest client |
| Hướng so với round trước | $1-\cos(\Delta_i,g_{t-1})$ | Center của round bị kéo lệch | Attacker ổn định theo thời gian |
| Norm ratio | $\log\big(\lVert\Delta_i\rVert/\mathrm{median}_j\lVert\Delta_j\rVert\big)$ | Scaling | Attack khớp norm |
| **Tỉ lệ dấu** | Tỉ lệ tọa độ dương, 0, âm | **ALIE**, Min-Max, Min-Sum | Sign-flip trên ResNet-18; có attack né riêng |
| Gần trùng lặp | $\max_{j\ne i}\cos(\Delta_i,\Delta_j)$ | Attacker thông đồng | Một attacker đơn; nhiễu nhỏ phá sự trùng lặp |
| Lệch theo layer $l$ | $\lVert\Delta_{i,l}-c_l\rVert/\mathrm{median}_j\lVert\Delta_{j,l}-c_l\rVert$ | Label-flip ở classifier | Giống honest client có nhãn lệch |

Danh sách feature ban đầu thiếu tỉ lệ dấu, trong khi đây là tín hiệu có bằng chứng công bố rõ nhất trước ALIE. SignGuard báo cáo 92,93 dưới LIE so với 47,37 của DnC và 42,58 của Multi-Krum trên CIFAR-10 ([SignGuard](https://ar5iv.labs.arxiv.org/html/2109.05872)) [page-summary]. Detector tạm trong repo đã log `e_sign` nhưng chưa đưa vào điểm số [Local: `oreh/fedhep_plus/detector.py`].

**Bước 2, chuẩn hóa trong round** để giảm phụ thuộc dataset: $\tilde x_{ik}=(x_{ik}-\mathrm{med}_j x_{jk})/(\mathrm{MAD}_j x_{jk}+\epsilon)$. Cách này hỏng khi attacker tiến gần nửa round.

**Bước 3, attention giữa các client.** Mỗi client là một token và không có positional encoding, nên đổi thứ tự client chỉ đổi thứ tự output ([Set Transformer](https://arxiv.org/abs/1810.00825)) [abstract]:

$$h_i=\mathrm{MLP}(\tilde x_i),\quad A_{ij}=\mathrm{softmax}_j\!\Big(\frac{(Qh_i)^\top(Kh_j)}{\sqrt d}\Big),\quad h_i'=h_i+\sum_j A_{ij}Vh_j,\quad z_i=w^\top h_i'+b$$

Nói đơn giản, client $i$ hỏi "những ai trong round giống hoặc bất thường như tôi?" trước khi tự chấm điểm. Mặt trái là token của attacker cũng ảnh hưởng điểm của honest client, nên phải thử **framing**: attacker tối ưu để đẩy $p$ của một honest client lên.

**Bước 4, đổi logit thành xác suất và sửa tỉ lệ attacker.** Train bằng binary cross-entropy trên nhãn "update này có bị sửa ở round này không". Sau đó fit $T$ và $b_{cal}$ trên các run giữ riêng:

$$p_i=\sigma\!\Big(\frac{z_i}{T}+b_{cal}+\log\frac{\pi_t}{1-\pi_t}-\log\frac{\pi_s}{1-\pi_s}\Big)$$

$\pi_s$ là tỉ lệ malicious ở tập calibration và $\pi_t$ là tỉ lệ khi chạy. Temperature scaling đến từ [Guo et al.](https://ar5iv.labs.arxiv.org/html/1706.04599) [page-summary], còn sửa prior theo công thức trong [Alexandari et al.](https://ar5iv.labs.arxiv.org/html/1901.06852) [page-summary]; dạng nhị phân này là [Suy luận]. Ví dụ, $p=0,90$ ở $\pi_s=0,5$ trở thành 0,50 khi $\pi_t=0,1$. Nếu loss dùng positive-class weight $w_{pos}$ và $b_{cal}$ chưa hấp thụ nó, trừ thêm $\log w_{pos}$.

Công thức này chỉ gần đúng: network nhìn cả round nên có thể đã tự đoán tỉ lệ attacker, và sửa thêm lần nữa sẽ đếm trùng. Trong thực tế $\pi_t$ không biết. Vì vậy hãy báo cáo kết quả ở nhiều mức $\pi_t$ và gọi output là **"điểm đã calibrate ở tỉ lệ $\pi_s$"**, không gọi là "xác suất client $i$ là attacker".

### Dùng xác suất: soft weight làm chính, counter làm bộ nhớ

Các nguồn đã mở không có so sánh trực tiếp giữa $(1-p)$, hard filtering và counter trên cùng một detector, nên đây là câu hỏi thực nghiệm. Công thức nền nên thử là:

$$w_i=n_i\,(1-p_i)\cdot\mathbb 1[p_i<\tau_{hard}]\cdot\mathbb 1[s_i\ge s_{acc}],\qquad \Delta_{agg}=\frac{\sum_i w_i\,\mathrm{clip}(\Delta_i)}{\sum_i w_i}$$

Trong đó $s_i$ là counter; bỏ thừa số cuối thì có bản soft thuần. Nếu $\sum_i w_i$ gần 0, giữ model cũ. **Clipping là bắt buộc.** Với 20% attacker, $p=0,8$ cho attacker và 0,1 cho honest, attacker vẫn giữ khoảng 5,3% tổng trọng số [Suy luận]; mức này nhỏ khi norm bị chặn nhưng nguy hiểm khi update bị scale. AAA cho thấy phần cắt cứng quan trọng: bỏ truncation làm attack success rate (ASR) trung bình tăng từ 7,94% lên 15,92% ([Table 1](https://arxiv.org/pdf/2102.05257)) [part].

**Saturating counter** lưu mức tin cậy $s\in[0,s_{max}]$: round tốt thì $s\leftarrow\min(s_{max},s+u)$, round xấu thì $s\leftarrow\max(0,s-D)$, và accept khi $s$ từ nửa thang trở lên. Client bị ignore vẫn nhận model, vẫn train và vẫn được chấm điểm, nên luôn có đường quay lại. Điều này khác Temporal Trust Tracking trong bản FedHEP hiện tại, vốn loại vĩnh viễn khi trust xuống dưới 0,2 [Local: `paper/sections/methodology.tex`]. Ý tưởng gần với các scheme có sẵn: [RECESS](https://arxiv.org/pdf/2310.05431) [part] chỉ cộng điểm sau một chuỗi round tốt, ví dụ 10, còn [FLARE](https://arxiv.org/html/2511.14715v1) [page-summary] cộng 0,05 và trừ 0,15. Hãy trình bày counter như một biến thể kỹ thuật.

Counter đối xứng 2-bit có một lỗ hổng cụ thể: từ mức đầy, một round xấu đưa $s$ từ 3 xuống 2, vẫn được accept. Bảng sau là Markov tính thẳng cho 30 round, giả định detector bắt đúng 90% round tấn công, báo nhầm 5% round sạch, và các round độc lập [Tính thêm]:

| Luật | Honest bị ignore ở FPR 5% | Honest bị ignore ở FPR 20% | Poison được accept, attack 1/4 round | Poison được accept, attack mọi round |
|---|---|---|---|---|
| Counter 2-bit, +1/−1 | 0,3% | 5,5% | **95,6%** | 6,0% |
| Counter 2-bit, +1/−2 | 5,4% | 26,0% | 9,9% | 1,6% |
| Counter 2-bit, +1/−1, **kèm cắt tức thời** | 5,0% | 20,8% | 10,0% | 2,1% |
| Chỉ cắt tức thời | 5,0% | 20,0% | 10,0% | 10,0% |

Bài học là **counter đối xứng không được quyết định một mình**. Nó che lỗi báo nhầm tốt nhưng bỏ lọt gần hết attack 1/4 round. Khi ghép với cắt tức thời, nó có thêm trí nhớ trước attacker bền bỉ mà gần như không tăng ignore nhầm. Giả định độc lập là lạc quan: một honest client có dữ liệu lạ sẽ bị báo nhầm lặp lại, không rải đều.

Giới hạn theo duty cycle cũng tính được. Nếu attacker tấn công tỉ lệ $a$ số round và bị bắt với xác suất $d$, trust trung bình chỉ giảm khi $a>u/\big(d(u+D)\big)$. Ghi chú 03 dùng công thức gần đúng, bỏ qua việc round tấn công bị bắt hụt cũng được cộng điểm. Với $d=0,9$, hồi phục 1, phạt 3, hai cách cho 27% và 28%, nên khác biệt nhỏ [Tính thêm].

### Dữ liệu mô phỏng, nhãn và cách chia tập

**Dùng CIFAR-10 cộng FEMNIST làm mặc định.** CIFAR-10 một mình chỉ đủ cho pilot: nó và CIFAR-100 cùng lấy từ 80 Million Tiny Images ([trang CIFAR](https://cave.cs.toronto.edu/kriz/cifar.html)), và cặp này đã được AAA thử. Detector không nhìn ảnh, nên rủi ro không phải label leakage mà là tuyên bố quá rộng. Thêm SVHN chỉ khi khoảng cách leave-one-dataset-out lớn. Ghi chú cũng đề cử SVHN làm target thứ hai, nhưng **một dataset không thể giữ cả hai vai**. Vì vậy hãy dành Tiny-ImageNet làm target thứ hai ngay từ đầu. Hai dataset với randomisation rộng là lựa chọn theo phán đoán; không có nguồn FL nào chứng minh con số tối ưu.

Mỗi run random α, số client, learning rate, local steps, số attacker, strength và lịch tấn công. Họ attack để giữ riêng là: ALIE; IPM cùng sign-flip; Min-Max cùng Min-Sum; label-flip. IPM và sign-flip đều gửi hướng âm, nên chỉ giữ riêng một trong hai là leak [Suy luận]. On-off và delayed onset là lịch, không phải họ. Cần cả bản attacker có jitter, nếu không detector chỉ học "ai gửi vector trùng nhau".

Chia tập theo **cả run, gom theo partition seed**, không theo client-round. Các round cạnh nhau gần như trùng lặp, và bản sạch lẫn bản bị tấn công của cùng seed chia sẻ honest client. Với attacker on-off, round honest mang nhãn 0 cho round head. Nhãn "client này bị kiểm soát" được giữ riêng và chỉ tính từ round tấn công đầu tiên.

### Thí nghiệm nhỏ nhất và các cổng

**Bước đầu là 21 run trên CIFAR-10**: 3 seed × 7 điều kiện (sạch, ALIE, IPM, sign-flip, Min-Max, Min-Sum, label-flip), khoảng 2 GPU-giờ. Mục đích là kiểm tra attack có gây hại, feature có tín hiệu, và đo tốc độ. Ba seed quá ít để kết luận về generalization.

Ghi chú 03 và 04 đề xuất hai thang model khác nhau. Hợp nhất lại thành: single feature tốt nhất, logistic regression, gradient boosting, DeepSet, rồi self-attention, kèm một one-class scorer chỉ học benign. GRU trong ghi chú 04 là phần lịch sử tùy chọn; phiên bản đầu nên để counter bên ngoài detector để tách lợi ích của một round khỏi lợi ích của trí nhớ. **Nếu logistic regression ngang attention, dùng logistic regression**, vì feature đã mang sẵn ngữ cảnh giữa client. Luận điểm "hơn công trình gần nhất" còn cần AAA train lại trên cùng attack, cộng SCCF và TTT của FedHEP làm baseline. Threat model của FedHEP nói server không có validation set sạch, nên FLTrust chỉ được so kèm ghi chú rằng nó có thêm root data.

| Cổng (ngưỡng đề xuất) | Tiếp tục | Nếu không đạt |
|---|---|---|
| G0 attack có hại | FedAvg mất ≥3 điểm ở ≥4/6 attack | Tăng strength hoặc round; không train trên attack vô hại |
| G1 tín hiệu | AUROC ≥0,90 trên họ quen, grouped CV | Sửa feature trước mọi việc khác |
| G2 họ attack lạ | Trung bình ≥0,80, không họ nào <0,65 | Thu hẹp claim, hoặc dùng one-class scorer |
| G3 dataset lạ | AUROC giảm ≤0,10 và hơn single feature tốt nhất ≥0,03 | Thêm SVHN và scale randomisation **một lần**; vẫn trượt thì dùng hand-crafted score |
| G4 đóng băng trên CIFAR-100 | AUROC ≥0,80; FPR ≤5%, TPR ≥50% ở ngưỡng đã khóa | AUROC <0,70 là transfer thất bại; AUROC tốt nhưng FPR lệch là lỗi calibration |
| G5 chi phí khi sạch | Mất ≤1 điểm trung bình, ≤2 điểm bottom-10% | Chuyển từ ignore sang down-weight |
| G6 hữu ích | Hơn baseline mạnh nhất ≥2 điểm, CI trên 0, lấp ≥50% khoảng cách tới oracle | **Dừng: không đáng độ phức tạp** |
| G7 adaptive | Attacker biết toàn bộ detector không đẩy accuracy xuống dưới robust baseline | Chỉ dùng kèm robust aggregator |

G7 không phải tùy chọn, vì detector đóng băng là mục tiêu cố định. Một adaptive attack từng khiến FLDetector bỏ lọt toàn bộ attacker trên FEMNIST (FNR = 1) trong mọi setting được thử ([Khan et al., 2025, Table 3](https://arxiv.org/pdf/2502.05211)) [part]. Hãy vẽ thiệt hại còn lại theo detection rate thay vì chỉ báo AUC: detector buộc attacker trở nên gần vô hại vẫn là thành công.

Kế hoạch đầy đủ trong ghi chú 04 là 84 run nguồn, 35 run chấm điểm thụ động, 140 run closed loop và 30 run adaptive, tức 289 run. Con số 84 nghe lớn nhưng chỉ chứa **12 partition seed độc lập** (2 dataset × 6 seed). Ngay cả khi 12/12 thành công, cận dưới một phía 95% cũng chỉ là 78% [Suy luận], nên learning curve theo số seed quan trọng hơn số dòng dữ liệu. Kế hoạch đó cũng thiếu hai thứ mà câu hỏi này cần: so sánh các cách dùng $p$, và target thứ hai. Bổ sung tối thiểu là khoảng 60 run (soft, cắt tức thời, counter kèm cắt; 4 điều kiện gồm sạch, on-off, delayed, label-flip; 5 seed) và 35 run chấm điểm trên Tiny-ImageNet [Tính thêm]. Trước đó, hãy phát lại các $p$ đã log qua từng luật để loại tham số counter tệ mà không cần train; phép phát lại này không thay được closed loop.

### Khi nào mới thêm generator

Đi theo thứ tự **công thức cố định, công thức randomised, rồi mới tới generator**. Các tìm kiếm không thấy paper nào so "chỉ formula attacks" với "thêm update malicious do GAN hoặc VAE sinh ra" để train FL detector, nên chưa có bằng chứng rằng generator đáng chi phí. Lý do tốt nhất để thử là attacker học bằng RL vượt các attack thủ công trong báo cáo của [Li et al., NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/file/e2ef0cae667dbe9bfdbcaed1bd91807b-Paper-Conference.pdf) [part]; chính bài đó thừa nhận quá trình train không ổn định.

Chỉ mở phase 2 khi cả ba điều kiện đúng: G1 đạt; G2 là điểm yếu chính; và randomisation về strength, hướng, tỉ lệ attacker và lịch đã được thử. Chỉ giữ generator nếu nó tăng AUROC trên họ attack giữ riêng ≥0,03 **với cùng số run** và không tăng FPR khi sạch [ngưỡng đề xuất]. Mỗi mẫu sinh ra phải qua harm check, vì generator dễ tạo update lừa được detector nhưng vô hại với FL; gán nhãn attack cho chúng sẽ làm tăng báo nhầm. Không chấm điểm detector trên chính mẫu của generator, vì đó là lập luận vòng tròn.

## Chỗ các ghi chú lệch nhau và cách xử lý

| Điểm lệch | Các phiên bản | Cách xử lý ở đây |
|---|---|---|
| Transfer khác dataset trong FL | Ghi chú 04: không thấy. Ghi chú 03: AAA có, CIFAR-10 sang CIFAR-100 | Theo ghi chú 03; không viết "chưa ai thử" |
| FPR chấp nhận được | G4 cho ≤5%; phép đếm cùng ghi chú: 5% là 18 lần loại nhầm mỗi run, cần gần 1% cho hard exclusion | 5% cho soft weight, 1% cho hard ignore; báo TPR ở cả hai |
| Thời gian mỗi run | 167 giây trên T4 (một job); 259-306 giây từ log (GPU chưa xác minh) | Ước tính theo khoảng; 289 run là 13-25 GPU-giờ, nên đo 3 run trước |
| Số run nguồn | Giao thức: 84. Khoảng hợp lý: 80-150 | Bắt đầu 84, quyết định bằng learning curve theo seed |
| Số parent tối thiểu | Accuracy: 4-6 parent. GP bỏ phiếu: 3 parent mỗi GP, từ 27 client | Không mâu thuẫn; hai vai trò khác nhau |
| Mức "thắng" | GP accuracy ≥1 điểm; GP robustness và detector ≥2 điểm | Giữ khác nhau và khóa bằng văn bản trước khi chạy |

Các ngưỡng **đã công bố** dễ bị nhầm với ngưỡng tự đặt gồm: AAA dùng $c=10$, $\varepsilon=0,5$, $T=5$ bước; SignGuard giữ norm ratio trong [0,1; 3,0]; và lý thuyết bucketing đòi tỉ lệ attacker dưới 1/4 cho Krum, dưới 1/2 cho geometric median ([Karimireddy et al.](https://arxiv.org/abs/2006.09365); ghi chú không ghi nhãn truy cập). Đó là giá trị trong setup của từng bài, không phải chuẩn cho FedHEP. Mọi cổng G0-G7 và mọi mốc 1, 2 hay 0,03 trong báo cáo là phán đoán kỹ thuật.

## Phải đọc tay trước khi nói bất cứ điều gì về novelty

Không tìm thấy bài trùng khớp trong một tìm kiếm giới hạn không chứng minh được tính mới. Google Scholar, IEEE Xplore, ACM và OpenReview chưa được tìm trực tiếp.

| Ưu tiên | Nguồn | Vì sao |
|---|---|---|
| 1 | [Luận văn Sarkhosh, Padua](https://thesis.unipd.it/handle/20.500.12608/109309) [snippet] | Inter-client attention cho trust score; PDF trả 403 |
| 1 | [Sibai, ICCV 2025](https://iccv.thecvf.com/virtual/2025/poster/2483) [abstract] | Meta-classifier từ shadow federation; cần xem split dataset và adaptive attack |
| 1 | [SHIELD, TDSC 2024](https://doi.org/10.1109/TDSC.2024.3472869) [abstract] | Robust rule riêng cho hierarchical FL |
| 2 | [Bài HCC 2025 về hierarchical FL](https://doi.org/10.1016/j.hcc.2025.100321) [snippet], [RoHFL](https://doi.org/10.1109/tits.2023.3243003) [abstract] | Độ sâu và attack ở 4 level |
| 2 | [FLAD, TDSC 2025](https://kar.kent.ac.uk/115395/) [abstract], [SD-CSFL, WACV 2026](https://wacv.thecvf.com/virtual/2026/poster/516) [snippet] | Feature học được; calibration tổng hợp |
| 2 | [PerMl-Fed](https://doi.org/10.1007/s10586-024-04289-7), [PFL-LLMGR](https://doi.org/10.1109/tce.2026.3749446) (chỉ tiêu đề) | Personalized multi-level FL, chưa rõ số tầng |
| 3 | [Poisoning clustered FL, S&P 2025](https://doi.org/10.1109/sp61157.2025.00163) [abstract], [arXiv 2211.05554](http://arxiv.org/abs/2211.05554), [TRDL](https://doi.org/10.1016/j.ins.2026.124501) (chưa mở) | Attack vào clustering; aggregation tối ưu; detector liên quan |

Ngoài ra cần rà các bài trích dẫn FeMAM, HiLoRA, DemLearn, FedCAM và AAA. Các bài trích AAA mới được sàng theo tiêu đề.

## Kết luận

Hai ý tưởng gặp nhau ở một điểm: trong cây FedHEP, thiệt hại phụ thuộc vào **việc một parent bị chiếm**, chứ không chỉ vào phần trăm attacker. Thêm tầng phía trên không ngăn được điều đó; một detector chấm từng client trước khi aggregate thì có thể. Thứ tự hợp lý là 21 run pilot cho detector, song song với Step 0 offline của GP. Đồng thời, hãy log vị trí attacker theo parent và thử cả placement dồn lẫn rải trong mọi thí nghiệm, vì báo cáo một placement ngẫu nhiên duy nhất có thể che mất kiểu hỏng quan trọng nhất.

Kết quả âm ở cả hai nhánh vẫn có giá trị nếu control đủ tốt. "Tầng cluster thứ hai không hơn super-cluster ngẫu nhiên ở 20 client" và "logistic regression ngang attention trên feature quan hệ" đều là những câu mà các nguồn đã đọc chưa trả lời. Điều có thể làm thay đổi khuyến nghị nhanh nhất không phải là thêm seed, mà là đọc luận văn Padua, Sibai và SHIELD.
