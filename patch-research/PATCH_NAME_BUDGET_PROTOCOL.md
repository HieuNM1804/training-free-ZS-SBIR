# Cần bao nhiêu đề cử để sửa một từ?

[Chỉ thay một xác suất](PATCH_NAME_CONTROL_RESULTS.md) bằng giá trị lớn nhất trong 49 ô của sketch, giữ mọi từ khác của Q. Dùng top 1 từ FP và top 1 từ Q hoặc giữ nguyên. Từ trùng tính một lần. Mở rộng từng phía tới 2, 4, 8, 16, 32. So với cùng số vị trí đầu riêng FP, Q và cực đại patch, tối đa 64. Kế thừa [đối chứng độ phủ](PATCH_CEILING_RESULTS.md).

**Hậu kiểm.** Dùng nhãn chọn AP tốt nhất toàn gallery và chọn trên A chấm B, đảo vai. Hòa ưu tiên Q gốc. Loại cặp đầu nếu thiếu +5 trên một split. Không tinh chỉnh bộ chọn theo độ dài. [Điều kiện](GOAL.md).
