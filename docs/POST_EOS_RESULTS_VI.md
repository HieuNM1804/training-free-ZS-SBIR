# Đọc semantic sau EOS: không cải thiện retrieval

**Kết luận:** dừng cấu hình. Thêm ba EOS và đọc EOS cuối giữ hiệu quả gần baseline nhưng không tạo mức tăng có ý nghĩa. Không tune số token, temperature hoặc fusion. Đây là đối chứng novelty thấp lấy động lực từ [Padding Tone, NAACL 2025](https://aclanthology.org/2025.naacl-long.389/), không phải tái lập pipeline text-to-image của bài gốc.

Giữ 601 concept, hai template drawing/photo, CLIP ViT-B/32 hiện có, scale 100 và semantic dot. Sketch vẫn dùng trung bình posterior original+flip. Native đọc EOS đầu; primary đọc EOS thứ tư; control đọc zero-padding ở cùng vị trí. Không thay attention hoặc checkpoint, không tối ưu token.

| Cấu hình | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Semantic baseline cache | 76,4591 | — | 71,6336 | — |
| Native text replay | 76,4582 | -0,0009 | 71,6210 | -0,0126 |
| **Thêm ba EOS, đọc cuối** | **76,4563** | **-0,0028** | **71,6080** | **-0,0256** |
| Đọc zero-padding cùng vị trí | 59,0859 | -17,3732 | 59,4614 | -12,1721 |

Pilot 768 query seed 42 mỗi split, full gallery 17.100/12.552 ảnh. Số query được cải thiện không đồng nghĩa mean AP tăng: primary cải thiện 451 query Ext-1 nhưng mAP vẫn gần như không đổi. Không tuyên bố hiệu quả dựa riêng trên số query thắng. Không chạy TU vì không đạt gate +2 điểm ở cả hai split, và chưa đạt mục tiêu +4–5 điểm.

Mọi số học và evaluation chạy trên Kaggle offline hai T4. Parameter hash trước/sau bất biến; mọi module eval, requires_grad false, inference_mode. Native token readout so với encode_text có sai số tối đa 5,97e-7. Thay token sau EOS không đổi trạng thái EOS đầu: causal-prefix error 0. Native text bank lệch cache tối đa 0,000631 drawing và 0,000529 photo; bảng báo native replay riêng.

Hai GPU tạo các bank khớp bit. Replay AP/P từng query cho ba điều kiện ở hai split sai số 0; source/evidence hashes khớp. Encoding gồm loading/checks mất 14,20/13,65 giây, evaluation 8,15/2,80 giây; không phải latency benchmark thuần.

[Verification](results/post-eos/verification.json), [Ext-1](results/post-eos/sketchy_1.json), [Ext-2](results/post-eos/sketchy_2.json). Bank tensors lớn giữ tại `/kaggle/working/clip-rank/post-eos-semantic-control/`; per-query tensors và nguồn thực thi đã lưu local. Archive SHA-256 `1ec6e83c6904691b5eaaac21242e279fa1c43b9fedccc1edf3afe9111c88d1bb`.

Kết quả chỉ đánh giá ba token và một vị trí đã định trước. Không chứng minh mọi post-EOS readout tương đương, nhưng chưa có cơ sở để phát triển cấu hình này thành contribution.
