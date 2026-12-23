# Khi giữ quyền khôi phục vector gốc, kết luận nào còn đúng?

[Kế hoạch](common_ray-plan.md) · [T4](../../../experiments/ext1_pair_replay/common_ray.py) · [Dữ liệu](common_ray.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/common_ray_report.py) · [Bootstrap](common_ray.txt)

Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo, Kaggle T4, `research/ordered-patch-cone`, gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Chẩn đoán bằng nhãn sau trích xuất, không dùng khi truy hồi. Tất cả giá trị trong bảng là cận dưới của mất AP tính theo điểm, không phải mAP của thuật toán. So với [cận gốc](pair_cone.md) qua [hoán vị](order_null.md) và [tách khối lượng](mass_order.md).

| Vector của 49 ô và điều kiện | Thứ tự attention | Hoán vị | Hiệu hai cận [95%] |
|---|---:|---:|---:|
| m đã có khối lượng, cùng có F |22,257|16,526|+5,731 [3,761, 7,879]|
| m/b, không buộc cùng có F |17,218|29,921|−12,703 [−16,328, −9,291]|
| m/b, cùng có F |17,218|19,617|−2,399 [−3,935, −0,981]|

Khôi phục F làm cận ngẫu nhiên giảm 10,304 điểm. Số cặp bắt buộc sai khi dùng thứ tự thật không đổi ở từng truy vấn. Tương tác giữa khối lượng và thứ tự còn 8,131 [6,602, 9,837], dương ở 25 lớp. Trên 1.345 sketch khó, hiệu hàng cuối là −6,755 [−11,225, −2,045]. Khi chỉ dùng ô có nét ở nhóm khó, khoảng [−7,418, 0,025] chạm 0.

Dữ liệu chống cách giải thích rằng thứ tự attention luôn sai. Tách phần chọn vị trí và độ lớn đã có trong vector là cần thiết khi so các ràng buộc. Cận có thể lỏng khác nhau. Đây là kết quả hình học có điều kiện trên gallery và một hoán vị cố định cho từng sketch. Chưa có bằng chứng tăng điểm thật từ việc nới ràng buộc, cũng chưa đủ cơ sở tuyên bố novelty của phương pháp. Không chọn hệ số hay đổi mốc.
