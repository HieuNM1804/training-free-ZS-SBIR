# Thực nghiệm trên ảnh gốc

Chỉ đo điểm với một đầu vào cho mỗi ảnh. [Điều kiện](../GOAL.md) · [Lịch sử gồm TTA](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/dcae52ce/patch-research/patchstudy/README.md)

Hậu tố `_1` là Sketchy Ext-1, `_2` là Ext-2. `metrics` lần lượt gồm mAP, P@K, % không có ảnh đúng trong top 200, hạng đúng đầu tiên trung bình và số ảnh đúng trong top 200.

[Bảng không TTA](original_scores.csv) · [Xuất lại](report_original.py)

[Self-self](../SELF_SELF_RESULTS.md) dùng nhánh `research/direct-self-self`, commit `858e6ab4`, A100 40 GB, seed 42. Chạy `self_encode.py` rồi `self_grade.py` trong môi trường FP. `qk_sum` là (AQQ + AKK)/2. `vs_*` ghi Δ và hai cận CI95 ghép theo lớp, 10.000 lượt. `inputs` lưu SHA-256 của tệp gốc trong runtime.

[Đối sánh](../BILATERAL_RESULTS.md) trên A100, nhánh `research/direct-bilateral-patches`. Chạy `bilateral_encode.py` rồi `bilateral_diag.py`. `drop` là giảm cosine × 1.000, `win_pct` là tỷ lệ thắng theo sketch và CI95.
