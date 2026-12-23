# Thay đúng một lớp là đủ để đảo kết luận về hiệu chỉnh tâm

[Kế hoạch](swap_class-plan.md) · [GPU](../../../experiments/ext1_pair_replay/swap_class.py) · [CPU](../../../experiments/ext1_pair_replay/swap_class_report.py) · [Số liệu](swap_class.npz) · [Bootstrap](swap_class.txt) · [Hai nửa ban đầu](half_shift.md)

Phân tích trên Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo, nhánh `research/sketch-ink-intercept`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Tesla T4. Tái tạo fixed-prefix sai số 0. Trung bình có nhãn chỉ dùng để chẩn đoán. Mỗi chiều đều báo hiệu **không có lớp query trừ có lớp query** ở cùng số lớp. S là trừ tâm sketch, D là trừ tâm sketch và cộng tâm photo nguồn. Khoảng 95% ghép cặp 5.000 bootstrap theo 25 lớp seed 42, cố định cách ghép, trọng số số truy vấn.

| Đầu đọc | Nhóm ban đầu | ΔS | ΔD | Δ(S−D) | Đổi cả nửa trừ đổi một lớp |
|---|---|---:|---:|---:|---:|
| Fixed | có lớp đích | +2,341 | −2,140 | +4,480 [3,765, 5,238] | −0,051 [−0,977, 0,869] |
| Fixed | thiếu lớp đích | +2,377 | −2,168 | +4,545 [3,786, 5,384] | −0,116 [−1,154, 0,892] |
| CLS | có lớp đích | +2,621 | −4,991 | +7,612 [6,667, 8,659] | −0,385 [−1,921, 1,046] |
| CLS | thiếu lớp đích | +2,652 | −5,019 | +7,671 [6,690, 8,834] | −0,444 [−2,193, 1,108] |

ΔS dương, ΔD âm và tương tác dương trên 25/25 lớp ở cả bốn hàng. Với fixed và nhóm ban đầu có lớp đích, S−D đi từ −0,347 lên +4,133. Phần dư ở cột cuối có CI chứa 0, chưa chứng minh tương đương. Vai trò của danh tính lớp thay thế và việc dùng lại tham chiếu giữa các truy vấn giới hạn suy rộng. Lớp thay đổi ở cả hai tâm nên chưa thể gán hiệu ứng riêng cho photo. Không dùng lợi ích khi biết lớp truy vấn làm mốc phương pháp.
