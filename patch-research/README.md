# Training-free ZS-SBIR · CLIP ViT-B/32

[Mục tiêu +5](GOAL.md) **chưa đạt**. Một sketch, một photo. Không TTA.

| mAP | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| [FP bỏ hướng giấy trắng](CANVAS_SPAN_RESULTS.md) | 70,29 (+1,14) | 66,60 (+1,91) |
| [Ghi riêng](FP_SHARED_WRITE_RESULTS.md) | 69,50 (+0,34) | 68,03 (+3,34) |
| [P376](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P1052/README.md) | 76,44 | 75,32 |
| [Độ bền photo](PHOTO_RETENTION_RESULTS.md) | 75,56 (−0,88) | 75,62 (+0,30) |
| [Tích hạng từ](TERM_RANKS_RESULTS.md) | 76,58 (+0,14) | 74,56 (−0,76) |

KD-SBIR, seed 42, giữ ảnh trùng. [Mức cắt](FP_WRITE_CUTOFF_RESULTS.md) · [Phiếu](PATCH_POPULARITY_RESULTS.md).

[Hạng thấp](TAIL_CAPACITY_RESULTS.md) · [Lọc chung](SHARED_VOCABULARY_RESULTS.md) · [Đọc chéo](CROSS_TASK.md) · [Hình dạng](SHAPE_TRACE_RESULTS.md) · [Tái dựng](SKETCH_RECONSTRUCTION_RESULTS.md) · [Hai phía](PATCH_COVARIANCE_RESULTS.md) · [Nét](INK_WORD_SOURCE_RESULTS.md) · [Ghép điểm](INK_CONDITIONAL_RESULTS.md) · [Nền](CANVAS_CONTROLS_RESULTS.md)

[Patch → text](ORACLE_PATCH_TEXT_RESULTS.md) · [Tầng](PATCH_ONSET_RESULTS.md) · [MLP](PATCH_WRITE_RESULTS.md) · [Chọn](PATCH_AGREEMENT_RESULTS.md) · [AUC](PATCH_OBJECTIVE_RESULTS.md) · [Tên](PATCH_WORD_AUC_RESULTS.md) · [Chiếu](FP_PROJECTION_LOSS_RESULTS.md) · [Đối thủ](SHARED_RIVAL_LIMIT_RESULTS.md) · [Bảng gốc](patchstudy/original_scores.csv) · [Mã](patchstudy/) · [Lịch sử](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/f16bd3e0/patch-research/README.md)
