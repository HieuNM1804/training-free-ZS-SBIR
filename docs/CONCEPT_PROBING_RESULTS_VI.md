# Can thiệp theo khái niệm: không qua falsification pilot

**Kết luận:** dừng construction đã định trước. Concept evidence giảm 10,2379/9,0056 điểm mAP ở Ext-1/Ext-2, còn kém đối chứng tráo donor. Không tune scale, tầng, số khái niệm hoặc màu ảnh tham chiếu; không chạy TU. Chưa có novelty claim hay contribution đạt mục tiêu.

| Cấu hình | Ext-1 mAP | Ext-2 mAP@200 |
|---|---:|---:|
| Semantic cache baseline | 75,3171 | 71,1520 |
| Native FP32 replay | 75,3314 | 71,1681 |
| **Concept evidence** | **65,0792** | **62,1463** |
| Tráo donor/readout concept | 70,2188 | 65,2822 |
| Native trừ blank, không concept intervention | 74,2036 | 69,6962 |

256 query seed 42 mỗi split, toàn bộ gallery 17.100/12.552 ảnh. Không so trực tiếp số mAP này với các pilot 768 query. Chỉ can thiệp CLS của block cuối; patch keys/values được chia sẻ để tính chính xác cả 601 donor trong một phép đọc. Original/flip posterior mean, text/photo bank và evaluator giữ nguyên. Nhãn chỉ dùng để chấm điểm.

## Hạn chế quan trọng của phép đưa text vào state

Pseudoinverse projection, bỏ affine LayerNorm rồi chuẩn hóa kênh tạo donor có mean cosine với text khoảng **0,5178**, min khoảng **0,4125**, dù top-1 word identity đạt **98,3361%**. Không phải một inverse chính xác. Việc chuẩn hóa lại trước affine LayerNorm có thể đổi hướng sau projection. Vì vậy, kết quả không phân biệt được thất bại của giả thuyết concept probing với sai lệch của construction donor. Không được tuyên bố phủ định mọi semantic intervention từ pilot này.

Phép tính block được xác minh: shared reader so với full block max error <=2,09e-7; native reader <=8,95e-8; permutation error 0; singleton error <=2,39e-7; identical real/reference patches cho evidence 0. Parameter hash trước/sau không đổi. Mọi module eval, requires_grad false, inference_mode; không gradient, optimizer hay training. Tất cả inference/decomposition/evaluation trên Kaggle offline hai T4.

Replay AP/P từng query cho cả bốn cấu hình sai số 0. Query indices, posterior sums, source/evidence hashes được kiểm tra. Encoding gồm loading/checks 14,75/14,09 giây; evaluation 2,85/0,56 giây. Không coi số này là benchmark latency thuần.

[Verification](results/concept-probe/verification.json), [Ext-1](results/concept-probe/sketchy_1.json), [Ext-2](results/concept-probe/sketchy_2.json). Posterior tensors lớn giữ tại Kaggle `/kaggle/working/clip-rank/counterfactual-concept-probing/`. Archive SHA-256 `297f354e525de2d2a576c7e05cab9260d7a7b4299d8d117b1943848dce29bf64`.
