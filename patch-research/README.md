# Training-free ZS-SBIR · CLIP ViT-B/32

[Mục tiêu +5](GOAL.md) **chưa đạt**. Một sketch gốc, một photo gốc. Không TTA, không dùng ảnh khác.

| mAP | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| [FP bỏ hướng giấy trắng](CANVAS_SPAN_RESULTS.md) | 70,29 (+1,14) | 66,60 (+1,91) |
| [Chọn phía patch](SIGNED_CAP_RESULTS.md) | 68,51 (−0,65) | 64,08 (−0,61) |
| [P376](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P1052/README.md) | 76,44 | 75,32 |
| [Độ bền photo](PHOTO_RETENTION_RESULTS.md) | 75,56 (−0,88) | 75,62 (+0,30) |
| [Tích hạng từ](TERM_RANKS_RESULTS.md) | 76,58 (+0,14) | 74,56 (−0,76) |

KD-SBIR, seed 42, giữ ảnh trùng. Đo Δ theo từng nhánh, trước khi làm tròn.

[Hạng thấp](TAIL_CAPACITY_RESULTS.md) · [Lọc chung](SHARED_VOCABULARY_RESULTS.md) · [Đọc chéo](CROSS_TASK.md) · [Hình dạng](SHAPE_TRACE_RESULTS.md) · [Góc](RIVAL_ANGLE_RESULTS.md) · [Dấu](AXIS_BALANCE_RESULTS.md)

[Đối thủ](TARGET_AMBIGUITY_RESULTS.md) · [Độ phủ patch](PATCH_RIVALS_RESULTS.md) · [Trừ patch](SKETCH_CONTRAST_RESULTS.md) · [Bảng gốc](patchstudy/original_scores.csv) · [Mã](patchstudy/) · [Lịch sử](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/513bcbbc/patch-research/README.md)
