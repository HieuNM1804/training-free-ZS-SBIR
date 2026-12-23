# Hiệu ứng của lớp trong tập tham chiếu

[Thiết kế](half_shift-plan.md) · [GPU](../../../experiments/ext1_pair_replay/half_shift.py) · [CPU](../../../experiments/ext1_pair_replay/half_shift_report.py) · [Dữ liệu](half_shift.npz) · [Bootstrap](half_shift.txt) · [So sánh đủ 25 lớp](native_shift.md)

Sketchy Ext‑1 phát triển, Kaggle T4, nhánh `research/sketch-ink-intercept`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Số liệu chỉ dùng chẩn đoán. Mỗi hàng giữ nguyên 14.179 sketch, 17.100 photo và mọi bản trùng. Chia 25 lớp thành hai nhóm 12 và 13 theo seed 42. Chọn nguồn tham chiếu từ nhóm có hoặc không có lớp truy vấn, luôn loại toàn bộ nguồn của truy vấn. Không trộn các bảng hạng. S và P là trung bình có cân bằng lớp của sketch và photo nguồn.

| Cách đọc | Nhóm tham chiếu | q−S | q−S+P | Chênh mAP và CI 95% |
|---|---|---:|---:|---:|
| CLS | Cùng nhóm |63,846|46,761|17,086 [12,125, 22,148]|
| CLS | Khác nhóm |66,201|41,889|24,312 [19,665, 29,325]|
| Fixed-prefix | Cùng nhóm |71,844|72,191|−0,347 [−2,093, 1,313]|
| Fixed-prefix | Khác nhóm |74,008|69,926|4,082 [2,634, 5,499]|

Trừ S cải thiện so với gốc ở cả bốn điều kiện. Lợi thế của trừ S so với chuyển tâm vẫn rõ trên CLS. Trên fixed-prefix chưa thể kết luận cách nào hơn trong cùng nhóm. Chênh lệch giữa hai cách hiệu chỉnh tăng 4,429 [3,364, 5,533] khi đổi sang nhóm khác, dương ở 24/25 lớp. Ở CLS mức thay đổi là 7,226 [5,561, 9,050]. Khoảng tin cậy theo lớp truy vấn, 5.000 lần, giữ cố định nhóm tham chiếu. Một phân hoạch đổi nhiều lớp cùng lúc, không định danh được riêng tác dụng của việc loại lớp truy vấn. Không tính 74,008 là kết quả phương pháp.
