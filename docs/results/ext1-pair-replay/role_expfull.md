# Độ tập trung của phân bố tên và thứ hạng trên toàn gallery

22/12/2026 · [Kế hoạch](role_expfull-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bexpfull.py) · [Z](../../../experiments/ext1_pair_replay/role_nexpfull.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_expfull_report.py) · [Bảng gốc](role_expfull.txt).

Trên Ext‑1 phát triển, giữ 14.179 sketch và 17.100 photo kể cả bản trùng. Mỗi hàng chỉ dùng một từ điển. L so cosine hai vector logit đã trừ trung bình. Q, G lần lượt đổi riêng phía sketch hoặc photo thành xác suất softmax. E so cosine hai phân bố. T lấy tích vô hướng hai phân bố. Báo mAP@all và CI95 của chênh lệch ghép theo 25 lớp, 5.000 lượt, seed 42.

| Từ điển | L | Q | G | E | T | T−E | Baseline chính thức trong lượt này |
|---|---:|---:|---:|---:|---:|---:|---:|
| 601 tên | 56,66 | 67,40 | 63,37 | 67,46 | 71,81 | +4,35 [−1,56, 9,19] | B1 68,80 |
| 32.875 token | 39,37 | 64,19 | 38,90 | 69,09 | 75,10 | +6,01 [3,29, 8,84] | Z 75,10 |

Với cùng sketch, T nhân E với chuẩn L2 của từng phân bố photo và một hằng số chung. Trên Z, bỏ chuẩn hóa tăng AP ở 21/25 lớp. Đó là thành phần đã có trong Z. Phép so 601 dùng logit sketch B1 và logit photo CLIP riêng cho L đến T, khác phép chấm của B1. Khoảng tin cậy T−E ở 601 chứa 0. Không coi hàng này là gain của một phương pháp trên B1. Chưa xác định mức đóng góp của việc hạ ảnh sai so với nâng ảnh đúng từ thống kê này.
