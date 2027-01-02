# Training-free ZS-SBIR · CLIP ViT-B/32

Một sketch, một photo, CLIP đóng băng. [Mục tiêu +5 và tính mới](GOAL.md) **chưa đạt**.

[Điểm 8 thí nghiệm](patchstudy/direct_scores.csv) · [Cận loại một nhóm khi có nhãn](patchstudy/one_rival_oracles.csv) · [Xuất lại bảng](patchstudy/report_direct.py)

| Mốc | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP bốn bản | 70,77 (+1,61) | 67,84 (+3,15) |
| P376 gốc | 76,44 | 75,32 |
| P376 bốn bản | 78,62 (+2,18) | 78,90 (+3,58) |
| [Thêm độ nhạy từng từ](SHARED_OCCLUSION_RESULTS.md) | 79,58 (+3,14) | 79,21 (+3,89) |

[Mốc so sánh](MATCHED_BASELINES_RESULTS.md) · [Sketch khó](FP_COMPLEMENT_RESULTS.md) · [Chọn bằng hình](FP_PROBE_RESULTS.md) · [Chọn bằng từ](FP_WORD_PROBE_RESULTS.md)

[Photo chọn từ](PATCH_CONDITIONING_RESULTS.md) · [Lỗi sát điểm](GAP_BOUND_RESULTS.md) · [Cận trộn điểm](FP_MAXIMUM_BOUND_RESULTS.md)

[Kích thước hình](INK_SCALE_RESULTS.md) · [Giãn khe](STROKE_SPACING_RESULTS.md) · [Lớp gây nhầm](ONE_RIVAL_RESULTS.md)

Chênh lệch so với mốc gốc từng nhánh. KD-SBIR, seed 42, giữ ảnh trùng. [Mã và JSON](patchstudy/) · [Lịch sử](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/4c61957f/patch-research/README.md).
