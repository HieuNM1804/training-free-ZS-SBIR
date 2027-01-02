# Thực nghiệm trên ảnh gốc

[Điều kiện](../GOAL.md) · [Bảng điểm](original_scores.csv) · [Xuất lại](report_original.py) · [Lịch sử có TTA](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/dcae52ce/patch-research/patchstudy/README.md)

`_1` và `_2` là Ext-1 và Ext-2. Thứ tự trong `metrics` gồm mAP, P@K, % trắng top 200, hạng đúng đầu trung bình, số ảnh đúng top 200. `vs_*` ghi Δ và CI95 ghép lớp, 10.000 lượt.

A100 40 GB, seed 42, chạy trong môi trường FP.

- [Self-self](../SELF_SELF_RESULTS.md) dùng `self_encode.py`, `self_grade.py`. `qk_sum` là (AQQ+AKK)/2.
- [Chẩn đoán](../BILATERAL_RESULTS.md) dùng `bilateral_encode.py`, `bilateral_diag.py`. `drop` là giảm cosine × 1.000.
- [Ghép](../RECIPROCAL_RESULTS.md) dùng `reciprocal_grade.py`, hậu kiểm `side_bound.py`. Nhánh `research/direct-reciprocal-influence` kế thừa `research/direct-bilateral-patches` và `research/direct-self-self`.
- [Hậu kiểm](../TRANSFER_CONTROL_RESULTS.md) dùng `patch_transfer.py` và `transfer_control.py`, nhánh `research/direct-patch-transfer`. Các phép chọn bằng nhãn chỉ phục vụ phân tích.

[Hai nhánh](../TERM_RANKS_RESULTS.md) dùng cùng `pair_language.py` và `direct_core.py`. Bảng CSV ghi mốc từng thí nghiệm ở cột `baseline`. [Tên lớp](../LABEL_PAIR_RESULTS.md) và [chọn từ trên nửa ảnh khác](../TAIL_CAPACITY_RESULTS.md) chỉ dùng để chẩn đoán.
