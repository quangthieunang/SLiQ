# Bàn giao nghiên cứu: QKD và hướng phát triển với QuanTA

**Ngày cập nhật:** 18/12/2026  
**Nhánh làm việc:** `paper-faithful-qkd`  
**Trạng thái:** Đang nghiên cứu, các thay đổi hiện tại chưa commit  
**Bài toán:** Class-Incremental Learning trên CUB-200 với ViT-B/16, không lưu exemplar

## 1. Tóm tắt nhanh

Repository ban đầu cài đặt `quan_adapter`: mỗi task học một bottleneck adapter, sau đó dùng một bộ nhận dạng task để chọn hoặc kết hợp adapter khi suy luận.

Phần đã bổ sung hiện thực một phiên bản gần với ý tưởng của paper QKD:

- Tạo task representation từ trọng số adapter bằng SVD.
- Dùng Quantum-Gated Task Modulation (QGTM) để sinh trọng số task `alpha`.
- Dùng `alpha` để kết hợp adapter và trọng số hóa knowledge distillation.
- Thêm các cấu hình đối chứng quantum/uniform và historical/fused.
- Thêm kiểm tra gradient cho mạch lượng tử.

Kết quả ban đầu cho thấy adapter vẫn học tốt, nhưng QGTM chưa học được routing có ý nghĩa: routing accuracy gần mức ngẫu nhiên và `alpha` gần phân phối đều. Vì vậy chưa nên chạy thêm thí nghiệm đầy đủ. Bước tiếp theo được đề xuất là xây dựng **QuanTA task adapter**, sau đó cải thiện router bằng **functional task signature**.

Tên ý tưởng tạm thời:

> **Functional Operator-Routed QuanTA Distillation for Class-Incremental Learning**

## 2. Trạng thái repository

### 2.1. File cũ đã sửa

| File | Nội dung thay đổi |
|---|---|
| `backbone/vit_quan_adapter.py` | Thêm đường chạy `paper_qkd`, QGTM, task bank, historical/fused routing, quantum/uniform controller và weighted/argmax inference |
| `models/quan_adapter.py` | Thêm loss QKD, logging thành phần loss, gradient QGTM và thống kê routing |
| `trainer.py` | Thêm `max_tasks_to_run` để chạy smoke test hoặc ablation ngắn |
| `utils/inc_net.py` | Truyền cấu hình QKD/routing/checkpoint xuống backbone |

### 2.2. File mới

| File | Vai trò |
|---|---|
| `backbone/paper_qkd.py` | Task representation bank, mạch lượng tử khả vi, QGTM, weighted KD, fusion và sparsity loss |
| `tests/test_paper_qkd.py` | Unit test cho gradient, SVD, QGTM, KD và fusion |
| `exps/cub/qkd_paper.json` | Cấu hình QKD đầy đủ, gần paper |
| `exps/cub/qkd_paper_smoke.json` | Chạy nhanh 3 task, 1 epoch |
| `exps/cub/qkd_ablation_historical_quantum_3task.json` | Historical routing + quantum controller |
| `exps/cub/qkd_ablation_fused_quantum_3task.json` | Current-inclusive fusion + quantum controller |
| `exps/cub/qkd_ablation_fused_uniform_3task.json` | Current-inclusive fusion + uniform controller |

### 2.3. Những điều cần nhớ

- `exps/cub/quan_adapter.json` gốc **không bị sửa**.
- Các file `__pycache__/*.pyc` chỉ là file Python tự sinh, không phải mã nguồn.
- Chưa có cấu hình `historical_uniform` trong repository local; trước đây cấu hình này chỉ được tạo thử trên máy SSH.
- Chưa có code QuanTA trong repository hiện tại.
- Chưa tích hợp EASE, mixed-state prototype, Quantum-PEFT hoặc QuanTA.
- Không xóa hàng loạt file trong thư mục OneDrive. Trước khi dọn file sinh tự động phải kiểm tra đúng đường dẫn và trạng thái đồng bộ.

## 3. Pipeline QKD hiện tại

### 3.1. Adapter

Mỗi transformer block có một adapter:

```text
768 -> Linear(64) -> ReLU -> Linear(768)
```

Mỗi task có một bộ gồm 12 adapter. Adapter task cũ được đóng băng; task mới tạo bộ adapter mới.

### 3.2. Task representation

`TaskRepresentationBank` ghép trọng số `up_proj` và chuyển vị của `down_proj`, sau đó dùng truncated SVD để tạo một vector task chuẩn hóa.

### 3.3. Quantum gate

QGTM chiếu sample feature và task representation thành góc lượng tử, đưa qua mạch `RY/RZ/CNOT`, tính fidelity rồi softmax:

```text
sample feature ----> quantum state --+
                                    fidelity -> score -> softmax -> alpha
task representation -> quantum state +
```

Mạch lượng tử đã được sửa từ `torch.tensor(...)` sang `torch.stack(...)` để gradient truyền về tham số góc.

### 3.4. Hai chế độ huấn luyện

**`historical_only`**

- `alpha` chỉ bao phủ adapter cũ.
- Cross-entropy được tính từ adapter mới.
- QGTM chủ yếu nhận gradient thông qua weighted KD.
- Gần công thức paper hơn nhưng tín hiệu học routing yếu.

**`include_current_fused`**

- Đưa cả adapter hiện tại vào routing pool.
- Feature sau fusion được dùng cho cross-entropy.
- QGTM nhận tín hiệu trực tiếp hơn từ CE.
- Đây là ablation ổn định hóa, không phải hiện thực nguyên văn paper.

### 3.5. Loss hiện tại

```text
L = L_CE + lambda_kd * L_QKD + lambda_sparse * L_sparse
```

KD chỉ áp dụng trên các lớp cũ. Thay đổi này tránh việc teacher cũ giám sát các lớp mới mà nó chưa từng học.

## 4. Kết quả thực nghiệm đã có

Các số dưới đây được ghi lại từ log và ảnh chụp trên máy SSH. Log đầy đủ chưa được đưa vào repository local, vì vậy cần sao lưu lại trước khi dùng trong báo cáo chính thức.

### 4.1. Baseline code phát hành

| Seed | Average Accuracy (%) | Forgetting (%) |
|---:|---:|---:|
| 1993 | 92.905 | 3.154 |
| 1994 | 93.406 | 3.880 |
| 1995 | 91.723 | 2.850 |
| **Trung bình** | **92.678** | **3.295** |

Với `init_lr=0.05`, seed 1993 cho Average Accuracy khoảng **93.469%**, gần kết quả paper khoảng **93.54%**. Điều này cho thấy baseline gốc có thể tái lập tương đối tốt khi dùng đúng cấu hình.

### 4.2. Historical + quantum, 3 task

| Seed | Average Accuracy (%) | Final Accuracy (%) | Forgetting (%) |
|---:|---:|---:|---:|
| 1993 | 88.047 | 77.70 | 12.545 |
| 1994 | 91.307 | 84.41 | 4.605 |
| 1995 | 89.283 | 83.80 | 3.230 |

Chế độ gần công thức paper chưa ổn định và seed 1993 suy giảm mạnh.

### 4.3. Fused quantum và fused uniform, 3 task

| Controller | Seed | Average Accuracy (%) | Final Accuracy (%) | Forgetting (%) |
|---|---:|---:|---:|---:|
| Quantum | 1993 | 90.413 | 83.95 | 9.990 |
| Quantum | 1994 | 92.197 | 86.24 | 2.725 |
| Quantum | 1995 | 91.753 | 87.43 | 5.895 |
| Uniform | 1993 | 90.200 | khoảng 83.03 | 10.200 |
| Uniform | 1994 | 91.777 | 86.24 | 1.675 |
| Uniform | 1995 | 91.427 | 86.87 | 6.105 |

Trung bình Average Accuracy:

- Fused quantum: khoảng **91.454%**.
- Fused uniform: khoảng **91.134%**.
- Chênh lệch: khoảng **+0.32 điểm phần trăm** cho quantum.

Mức tăng này nhỏ và chưa đủ để chứng minh đóng góp của quantum routing. Routing accuracy quan sát được xấp xỉ 32--33%, gần mức ngẫu nhiên của bài toán 3 task; `alpha` cũng gần `[1/3, 1/3, 1/3]`.

## 5. Các vấn đề kỹ thuật đã phát hiện

### 5.1. L1 sparsity trên softmax là hằng số

Hiện tại paper-exact loss dùng:

```text
L_sparse = ||alpha||_1
```

Vì `alpha = softmax(scores)`, ta luôn có:

```text
sum(alpha) = 1
```

Do đó loss này không tạo gradient sparsity. Cần giữ nó cho tái lập paper, nhưng phương pháp cải tiến nên dùng một trong các lựa chọn:

- Entropy minimization.
- Sparsemax.
- Entmax 1.5.
- Top-k routing với straight-through estimator.

### 5.2. Current task representation có thể bị stale

Trong `include_current_fused`, current task representation chỉ được tính khi cache đang `None`. Nó có thể được tạo từ adapter gần trạng thái khởi tạo rồi giữ nguyên trong khi adapter tiếp tục cập nhật.

Cần sửa bằng một trong hai cách:

- Refresh representation sau mỗi epoch.
- Refresh theo chu kỳ `N` step dưới `torch.no_grad()`.
- Không cache trong smoke test để kiểm tra ảnh hưởng.

### 5.3. Sample feature của router phụ thuộc adapter task 0

Router hiện dùng feature từ adapter cũ đầu tiên làm sample feature. Khi số task tăng, biểu diễn này có thể thiên lệch về task 0.

Phương án tốt hơn:

- Feature từ frozen backbone, không qua task adapter.
- Một shared projection nhỏ dành riêng cho router.
- Prototype-calibrated feature.

### 5.4. Teacher classifier chưa phải snapshot đóng băng hoàn toàn

Teacher feature đến từ adapter cũ đã đóng băng, nhưng logits được tính bằng classifier head hiện tại. Head này vẫn thay đổi khi học task mới, nên teacher không hoàn toàn cố định.

Cần thử:

- Snapshot old classifier trước mỗi task.
- Hoặc snapshot toàn bộ old logits head cho phần lớp cũ.
- So sánh với shared evolving head như hiện tại.

### 5.5. Weighted fusion không mở rộng tốt theo số task

Inference hiện chạy tất cả adapter rồi mới weighted fusion. Chi phí tăng gần tuyến tính theo số task. Khi đủ 10 task, ưu điểm parameter efficiency không đồng nghĩa với inference efficiency.

Giải pháp hướng tới:

- Router chạy trước trên backbone feature.
- Chọn top-1 hoặc top-2 adapter.
- Chỉ thực thi adapter đã chọn.

## 6. QuanTA mang lại điều gì?

QuanTA là Quantum-informed Tensor Adaptation. Với hidden vector chiều `d`, QuanTA reshape thành nhiều trục:

```text
d = d1 * d2 * ... * dN
```

Sau đó áp dụng tuần tự các tensor gate lên từng cặp trục. Nếu các local gate full-rank, operator tổng hợp cũng có thể full-rank.

Với ViT-B/16:

```text
768 = 8 * 8 * 12
```

Nếu dùng ba gate trên các cặp trục `(0,1)`, `(0,2)`, `(1,2)`, số tham số trainable mỗi block là:

```text
(8*8)^2 + (8*12)^2 + (8*12)^2 = 22,528
```

Adapter hiện tại có xấp xỉ:

```text
2 * 768 * 64 = 98,304
```

tham số trọng số mỗi block. Cấu hình QuanTA trên có khoảng 4.4 lần ít tham số trainable hơn, dù vẫn cần tính thêm bộ tensor đóng băng `S` phục vụ zero-update initialization.

QuanTA khởi tạo theo:

```text
delta_h = T_theta(h) - S(h)
```

Trong đó `S` là bản sao đóng băng của `T` lúc khởi tạo. Ban đầu `delta_h = 0`, nhưng gradient vẫn truyền qua mọi gate của `T_theta`.

## 7. Hướng nghiên cứu đề xuất

### 7.1. Cấp 1: QuanTA thay bottleneck adapter

Thêm lựa chọn:

```json
"adapter_type": "quanta"
```

và giữ nguyên router hiện tại. Mục tiêu của cấp này chỉ là trả lời:

> QuanTA high-rank có tốt hơn bottleneck adapter trong CIL khi cùng hoặc ít hơn số tham số không?

Đây là bước bắt buộc để tách đóng góp của adapter khỏi đóng góp của router.

### 7.2. Cấp 2: Functional task signature

Không dùng SVD của trọng số adapter. Thay vào đó, cho mỗi task một tập probe cố định `P` và tính phản ứng của QuanTA operator:

```text
k_t = Project(mean_j(T_t(p_j) - S_t(p_j)))
```

`k_t` là functional signature của task `t`. Nó mô tả adapter làm gì thay vì chỉ mô tả trọng số của adapter.

QGTM sau đó tính:

```text
alpha_t(x) = softmax(Fidelity(Q(z_x), Q(k_t)) / temperature)
```

Ưu điểm:

- Signature được tính offline sau khi học xong task.
- Router không cần chạy tất cả adapter cho mỗi sample.
- Liên kết QuanTA với QKD chặt hơn việc chỉ thay module adapter.

### 7.3. Cấp 3: Routing loss và prototype replay

Thêm loss:

```text
L = L_CE
  + lambda_kd * L_interaction_KD
  + lambda_route * L_route
  + lambda_sharp * H(alpha)
```

Trong đó:

- `L_route`: phân loại task từ feature.
- `H(alpha)`: entropy, minimize để alpha rõ ràng hơn.
- Prototype feature cũ được dùng để tiếp tục dạy router mà không lưu ảnh.

Trong KD nên dùng:

```text
stop_gradient(alpha)
```

để router không học cách né teacher khó bằng cách giảm trọng số teacher đó.

### 7.4. Cấp 4: Hard hoặc top-k inference

Pipeline mong muốn:

```text
image
  -> frozen backbone feature
  -> functional QGTM router
  -> chọn top-1/top-2 QuanTA task operator
  -> classifier
```

Điều này tránh chạy toàn bộ task adapter như weighted fusion hiện tại.

### 7.5. Hướng nâng cao: shared QuanTA gate bank

Thay vì mỗi task lưu toàn bộ operator, dùng một ngân hàng gate chung và mỗi task chỉ lưu hệ số phối hợp:

```text
T_task = compose(sum_k c_task,k * G_k)
```

QGTM có thể trộn hệ số task rồi chỉ chạy một operator. Đây là hướng mới hơn nhưng rủi ro cao, chỉ nên làm sau khi QuanTA adapter độc lập đã hoạt động.

## 8. Kế hoạch triển khai đề xuất

### Giai đoạn 0: Đóng băng baseline

- [ ] Kiểm tra lại `git status` và `git diff`.
- [ ] Không đưa `__pycache__` vào commit.
- [ ] Commit toàn bộ bản QKD hiện tại như một mốc riêng.
- [ ] Sao lưu log SSH quan trọng vào thư mục `run_logs/` hoặc nơi lưu ngoài OneDrive.
- [ ] Ghi lại phiên bản Python, PyTorch, timm, CUDA và checkpoint.

**Điều kiện hoàn thành:** Có thể quay lại đúng baseline QKD bằng một commit/tag.

### Giai đoạn 1: QuanTA adapter tối thiểu

Dự kiến thêm:

```text
backbone/quanta_adapter.py
tests/test_quanta_adapter.py
exps/cub/quanta_qkd_smoke.json
```

Interface đề xuất:

```python
class QuanTAAdapter(nn.Module):
    def __init__(self, hidden_dim, tensor_dims, gate_pairs, scale=1.0):
        ...

    def forward(self, x):
        # Return T_theta(x) - S(x)
        ...
```

Yêu cầu:

- [ ] Hỗ trợ input `[batch, tokens, hidden_dim]`.
- [ ] Khởi tạo cho output update bằng 0.
- [ ] Gradient khác 0 tới tất cả trainable gate.
- [ ] Không sửa class `Adapter` cũ.
- [ ] Chọn bằng config `adapter_type`.
- [ ] Ghi log số trainable parameters.

**Điều kiện hoàn thành:** Unit test pass và smoke test task 0 không có `nan/inf`.

### Giai đoạn 2: So sánh adapter công bằng

Chạy 3 task, seed 1993 trước:

| ID | Adapter | Router |
|---|---|---|
| A | Bottleneck | Uniform |
| B | Bottleneck | QGTM |
| C | QuanTA | Uniform |
| D | QuanTA | QGTM hiện tại |

Phải parameter-match hoặc báo cáo chính xác chênh lệch tham số.

**Tiêu chí tiếp tục:** QuanTA không được giảm Average Accuracy quá 0.5 điểm so với bottleneck trong khi dùng ít tham số hơn; tốt nhất phải cải thiện accuracy hoặc forgetting.

### Giai đoạn 3: Functional router

- [ ] Thêm fixed probe bank.
- [ ] Tạo functional signature sau mỗi task.
- [ ] Dùng backbone feature làm sample feature.
- [ ] Thêm route CE và entropy/entmax.
- [ ] Log routing accuracy, entropy, ECE và confusion matrix.

**Tiêu chí tiếp tục:** Routing accuracy 3 task phải cao hơn rõ rệt mức ngẫu nhiên 33.3%; mục tiêu ban đầu tối thiểu 60%.

### Giai đoạn 4: Full experiment

Chỉ chạy sau khi giai đoạn 2 và 3 đạt điều kiện:

- [ ] 10 task CUB-200.
- [ ] Seeds 1993, 1994, 1995.
- [ ] Baseline phát hành.
- [ ] QKD paper-faithful.
- [ ] QuanTA + uniform.
- [ ] QuanTA + functional QGTM.
- [ ] Ablation bỏ KD, bỏ route loss, bỏ sparsity.

## 9. Unit test bắt buộc cho QuanTA

1. **Shape test:** Input và output có cùng shape.
2. **Identity initialization:** Update ban đầu gần 0.
3. **Gradient test:** Mọi gate trainable đều nhận gradient hữu hạn và khác 0.
4. **Rank test:** Với mô hình nhỏ, materialize operator và xác nhận effective rank cao hơn bottleneck rank tương ứng.
5. **Parameter-count test:** Số tham số đúng với cấu hình tensor dimensions và gate pairs.
6. **Serialization test:** Save/load giữ nguyên output.
7. **Determinism test:** Cùng seed tạo cùng initialization và output.
8. **Numerical test:** Không xuất hiện `nan/inf` với batch nhỏ và AMP.

## 10. Ma trận ablation cuối cùng

| Nhóm | Adapter | Task signature | Controller | KD | Mục tiêu |
|---|---|---|---|---|---|
| Baseline | Bottleneck | Không | Uniform | Không | Mốc thấp nhất |
| QKD hiện tại | Bottleneck | SVD weight | Quantum | Có | Tái lập QKD |
| Adapter-only | QuanTA | Không | Uniform | Không hoặc chuẩn | Đóng góp high-rank |
| Simple hybrid | QuanTA | SVD/operator weight | Quantum | Có | Kết hợp đơn giản |
| Proposed | QuanTA | Functional probe | Quantum | Có | Phương pháp đầy đủ |
| Router control | QuanTA | Functional probe | MLP/cosine | Có | Quantum có thật sự cần không? |
| Sparsity control | QuanTA | Functional probe | Quantum + entmax | Có | Sparse routing thực sự |

Không được bỏ MLP/cosine control. Nếu quantum router không hơn classical router với cùng số tham số, không thể kết luận lợi ích đến từ quantum mechanism.

## 11. Metrics cần báo cáo

### Chất lượng CIL

- Average Accuracy.
- Final Accuracy.
- Forgetting.
- Old/new class accuracy.
- Accuracy matrix theo task.

### Chất lượng router

- Routing accuracy.
- Confusion matrix.
- Entropy trung bình của `alpha`.
- Expected Calibration Error.
- Tỷ lệ top-1/top-2 đúng.

### Hiệu quả

- Trainable parameters mỗi task.
- Tổng storage sau 10 task.
- Peak GPU memory.
- Training time mỗi task.
- Inference latency và throughput.
- Số adapter/operator được chạy trên mỗi sample.

### Kiểm chứng high-rank

- Effective rank của update operator.
- Singular-value spectrum.
- So sánh rank với bottleneck 64.
- Accuracy theo parameter budget.

## 12. Những việc chưa nên làm

- Chưa chạy full 10 task cho nhiều seed trước khi unit test QuanTA và 3-task ablation đạt yêu cầu.
- Không thay trực tiếp adapter cũ; phải giữ config switch để tái lập baseline.
- Không tuyên bố “quantum advantage”; hiện chưa có bằng chứng quantum controller hơn classical controller.
- Không tuyên bố QuanTA hoàn toàn không có inference overhead trong task-agnostic CIL; router vẫn có chi phí.
- Không dùng test set để chọn tensor dimensions, lambda hoặc temperature.
- Không kết luận từ một seed.
- Không gộp cùng lúc QuanTA, prototype, entmax và shared gate bank trong thí nghiệm đầu tiên; sẽ không xác định được thành phần nào tạo cải thiện.

## 13. Quyết định nghiên cứu đề xuất

Hướng ưu tiên là:

1. Hiện thực QuanTA như một adapter thay thế có config switch.
2. Chứng minh riêng lợi ích high-rank bằng uniform routing.
3. Thay SVD task representation bằng functional operator signature.
4. Huấn luyện router bằng route loss và sparsity thực sự.
5. Sau cùng mới tối ưu hard/top-k inference và shared gate bank.

Nếu QuanTA không cải thiện accuracy/forgetting khi parameter-match, vẫn có thể giữ nó như một nhánh efficiency nếu giảm đáng kể trainable parameters và storage. Nếu functional router vẫn gần ngẫu nhiên, cần quay lại prototype-based routing thay vì tiếp tục tăng độ sâu mạch lượng tử.

## 14. Tài liệu tham khảo chính

1. Paper QKD đang được tái lập: *Quantum-Gated Task-interaction Knowledge Distillation for Pre-trained Model-based Class-Incremental Learning*.
2. Zhuo Chen et al., *QuanTA: Efficient High-Rank Fine-Tuning of LLMs with Quantum-Informed Tensor Adaptation*, NeurIPS 2024, arXiv:2406.00132.
3. Repository chính thức QuanTA: `https://github.com/quanta-fine-tuning/quanta`.
4. Các tài liệu liên quan đã thu thập: EASE, Quantum-PEFT và mixed-state prototypes. Các ý tưởng từ những tài liệu này chưa được hiện thực trong code hiện tại.

---

**Bước tiếp theo cụ thể:** tạo `backbone/quanta_adapter.py` và `tests/test_quanta_adapter.py`, chỉ thêm config switch; chưa thay đổi kết quả baseline và chưa chạy full experiment.
