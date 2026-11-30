# Preimage đúng không đủ để tạo phép hỏi khái niệm hữu ích

**Kết luận:** dừng ứng viên. Ánh xạ đã được sửa để donor chiếu đúng về concept, nhưng retrieval vẫn giảm và không vượt đối chứng tráo concept. Không tune layer, nullspace, scale hoặc reference sau kết quả này. Không chạy TU.

| Cấu hình, 256 query seed 42 | Ext-1 mAP | Ext-2 mAP@200 |
|---|---:|---:|
| Semantic baseline cache | 75,3171 | 71,1520 |
| Native replay | 75,3314 | 71,1681 |
| Concept evidence, preimage đúng | 69,5956 | 68,4401 |
| Tráo donor/readout concept | 71,0514 | 68,5271 |
| Native trừ blank | 74,2036 | 69,6962 |

Primary giảm **5,7215 / 2,7119 điểm mAP**. Full gallery 17.100/12.552 ảnh, cùng 601 concept và hai-view sketch posterior mean. Bản sửa chỉ thay construction donor; pilot âm trước giữ nguyên trong hồ sơ.

Mỗi donor trong pilot đều có cosine với target >0,99999, mean error tối đa 8,39e-9 và std error tối đa 1,20e-7. Khả năng dựng preimage đúng chỉ chứng minh tính chất của LayerNorm và projection. Nó không chứng minh state đó thuộc phân phối hoạt hóa tự nhiên hoặc block cuối sẽ xử lý nó như một câu hỏi ngữ nghĩa. Việc không vượt permutation control bác bỏ lợi ích cần thiết của liên kết donor-concept trong cấu hình này.

Shared CLS reader khớp full-block trong 2,91e-7; native reader trong 8,95e-8; permutation error 0; identical real/reference patches cho evidence 0. Hash parameters trước/sau không đổi, mọi module eval, requires_grad false và inference_mode. Không gradient/training. Mọi số học và evaluation chạy trên Kaggle offline hai T4.

Replay AP/P từng query cho cả bốn điều kiện ở hai split sai số 0. Query indices, posterior sums, source/evidence hashes đã kiểm tra. Encoding gồm loading/checks 16,65/15,80 giây; evaluation 2,99/0,65 giây. Các số này không phải benchmark latency thuần.

[Verification](results/exact-probe/verification.json), [Ext-1](results/exact-probe/sketchy_1.json), [Ext-2](results/exact-probe/sketchy_2.json). Archive SHA-256 `37d060e757d042e096992329a3f143a11a34ab14d255ca382eeb1259d05794b0`. Tensors lớn giữ tại `/kaggle/working/clip-rank/exact-concept-probing/`. Novelty chưa được xác lập; mục tiêu method mới +4–5 mAP chưa đạt.
