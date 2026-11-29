# Đọc đóng góp danh từ vào EOS: thất bại

**Kết luận:** dừng cấu hình. Đọc riêng noun→EOS giảm 9,1780 điểm mAP ở Ext-1 và 14,6993 điểm ở Ext-2; còn kém đọc toàn bộ đóng góp attention. Không có cơ sở từ pilot này để phát triển giả thuyết tách template thành contribution mới.

Prior art trực tiếp: [Feature Decomposition-Recomposition, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Xue_Feature_Decomposition-Recomposition_in_Large_Vision-Language_Model_for_Few-Shot_Class-Incremental_Learning_ICCV_2025_paper.pdf). Thí nghiệm chỉ dùng thành phần đọc đóng góp token→EOS, không triển khai phần learning/recomposition của bài gốc. **Novelty thấp, không phải tái lập đầy đủ.**

| Cấu hình | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Semantic cache baseline | 76,4591 | — | 71,6336 | — |
| Native text replay | 76,4582 | -0,0009 | 71,6210 | -0,0126 |
| **Noun contribution** | **67,2811** | **-9,1780** | **56,9342** | **-14,6993** |
| All-source attention contribution | 69,6877 | -6,7714 | 59,6770 | -11,9565 |

768 query seed 42 mỗi split, toàn bộ gallery 17.100/12.552 ảnh, cùng 601 concept và text templates. Raw contribution bỏ value/output biases và không qua final LayerNorm; đây là quy ước readout, không phải attribution chính xác qua LayerNorm. Native attention không thay đổi, không renormalize noun subset. Không tune tầng, normalization hoặc vị trí readout sau kết quả âm; không chạy TU.

Lần đầu dừng trước scoring do kiểm tra BPE span thất bại: 14 tên có ngoặc kết thúc bằng token gộp `).`. Bản sửa xác minh đầy đủ token của hậu tố tên kèm dấu chấm, bỏ dấu chấm khi là token riêng và giữ token gộp không thể tách. Không đổi tên hay template. Nguồn và logs lần lỗi giữ tại `results/noun-eos/failed-initial/`; cả hai PID cũ đã terminal trước khi chạy lại.

Mọi số học/inference/evaluation trên Kaggle offline hai T4. Không gradient, optimizer hoặc training; toàn bộ module eval, parameters requires_grad false và inference_mode. Parameter hash trước/sau bất biến. Tái dựng attention native sai số max 1,79e-6, cộng noun+complement khớp all-source trong 4,77e-7. Noun spans được xác minh cả 601 từ ở hai template. Hai GPU tạo text banks khớp bit; replay per-query AP/P cả ba điều kiện ở hai split sai số 0. Source/evidence hashes khớp.

[Verification](results/noun-eos/verification.json), [Ext-1](results/noun-eos/sketchy_1.json), [Ext-2](results/noun-eos/sketchy_2.json). Banks lớn giữ tại `/kaggle/working/clip-rank/noun-eos-contribution-control/`. Archive SHA-256 `065f3e743a5b6bdfdc9f29f59af1a3c33bfd65a3649d6967b110affa0e367de2`. Mục tiêu +4–5 mAP và nguyên lý độc lập vẫn chưa đạt.
