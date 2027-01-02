# Training-free ZS-SBIR · CLIP ViT-B/32

Một sketch, một photo, không học thêm và không dùng hàng xóm. [Mục tiêu](GOAL.md) là tăng 5 điểm mAP trên cả hai split và chứng minh đóng góp mới. **Chưa đạt.**

| Mốc | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP bốn bản | 70,77 (+1,61) | 67,84 (+3,15) |
| P376 gốc | 76,44 | 75,32 |
| P376 bốn bản | 78,62 (+2,18) | 78,90 (+3,58) |

[Mốc so sánh](MATCHED_BASELINES_RESULTS.md) · [Sketch khó](FP_COMPLEMENT_RESULTS.md) · [Chọn bằng hình](FP_PROBE_RESULTS.md) · [Chọn bằng từ](FP_WORD_PROBE_RESULTS.md)

[Lật ngang](FP_REFLECTION_RESULTS.md) · [Chấm chéo](FP_CROSS_CHECK_RESULTS.md) · [Cận xếp hạng](FP_ORDER_BOUND_RESULTS.md) · [Cận trộn điểm](FP_MAXIMUM_BOUND_RESULTS.md)

KD-SBIR, P@100 / P@200, seed 42, giữ ảnh trùng. Chỉ dùng nhãn khi đánh giá. Kết quả có nhãn là chẩn đoán. Mã, cấu hình và số liệu ở [patchstudy](patchstudy/). [Lịch sử và tái lập](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/2b0541ae/patch-research/README.md).
