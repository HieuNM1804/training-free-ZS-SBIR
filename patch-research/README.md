# Training-free ZS-SBIR · CLIP ViT-B/32

[Mục tiêu +5](GOAL.md) **chưa đạt**. Một sketch gốc, một photo gốc. Không TTA, không dùng ảnh khác.

| mAP | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| [FP bỏ hướng giấy trắng](CANVAS_SPAN_RESULTS.md) | 70,29 (+1,14) | 66,60 (+1,91) |
| [Khớp hai chiều](RECIPROCAL_RESULTS.md) | 69,51 (+0,35) | 65,24 (+0,54) |
| [P376](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P1052/README.md) | 76,44 | 75,32 |
| [Lấy cực đại trên Q và 49 patch](LOCAL_ENVELOPE_RESULTS.md) | 63,69 (−12,75) | 59,26 (−16,06) |
| [Tích hạng từ](TERM_RANKS_RESULTS.md) | 76,58 (+0,14) | 74,56 (−0,76) |

KD-SBIR, seed 42, giữ ảnh trùng. Đo Δ theo từng nhánh, trước khi làm tròn.

[Chẩn đoán từ hạng thấp](TAIL_CAPACITY_RESULTS.md) · [Bảng từ](TERM_SPECIFICITY_RESULTS.md) · [Gọi tên bằng patch](PATCH_NAMING_RESULTS.md) · [Từ điển thị giác](VISUAL_DICTIONARY_RESULTS.md)

[Đối chứng patch](TRANSFER_CONTROL_RESULTS.md) · [Self-self](SELF_SELF_RESULTS.md) · [Bảng gốc](patchstudy/original_scores.csv) · [Mã](patchstudy/) · [Lịch sử](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/d6095d03/patch-research/README.md)
