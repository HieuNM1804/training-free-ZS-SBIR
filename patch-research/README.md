# Training-free ZS-SBIR · CLIP ViT-B/32

[Mục tiêu +5](GOAL.md) **chưa đạt**. Một sketch gốc, một photo gốc. Không TTA, không dùng ảnh khác.

| mAP | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| [FP bỏ hướng giấy trắng](CANVAS_SPAN_RESULTS.md) | 70,29 (+1,14) | 66,60 (+1,91) |
| [Đổi theo phiếu](PATCH_COALITION_RESULTS.md) | 66,70 (−2,46) | 62,83 (−1,86) |
| [Chọn cặp giống nhau](PATCH_QUARTETS_RESULTS.md) | 65,99 (−3,17) | 62,41 (−2,28) |
| [FP + VV hai phía](SELF_SELF_RESULTS.md) | 68,36 (−0,80) | 63,76 (−0,93) |
| P376 | 76,44 | 75,32 |

KD-SBIR, seed 42, giữ ảnh trùng. Đo Δ theo từng nhánh, trước khi làm tròn.

[Bảng gốc](patchstudy/original_scores.csv) · [Query](PAIRED_ROUTING_RESULTS.md) · [Mức cắt](ROUTING_CUTOFF_RESULTS.md) · [Bỏ patch](PATCH_MARGINAL_RESULTS.md) · [Đối chứng xoay](PATCH_ORIENTATION_RESULTS.md) · [Mã](patchstudy/) · [Lịch sử gồm TTA](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/dcae52ce/patch-research/README.md)
