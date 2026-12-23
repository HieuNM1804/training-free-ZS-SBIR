# Attention gốc giúp cả hai bản vẽ trong cặp

22/12/2026 · [Kế hoạch](role_pairplace-plan.md) · [Phân tích](../../../experiments/ext1_pair_replay/role_pairplace_report.py) · [Số liệu](role_pairplace.txt) · [Can thiệp](role_nativeplace.md).

35.852 cặp sketch cùng ảnh nguồn. Xác định bản dễ trong từng cặp bằng khả năng tìm sketch khác nguồn sau block 10. Giữ nguyên ảnh và độ sâu hai phía, so attention gốc A với attention đều U tại 49 patch cuối của sketch, giữ khối lượng từng head, self và MLP. Đơn vị điểm AP toàn bảng, cân đều cặp trong nguồn, nguồn trong lớp, 25 lớp bằng nhau. Bootstrap 5.000 lần seed 42. Đây là hậu kiểm kết quả đã có.

| Hệ | A−U dễ | A−U khó | Chênh dễ trừ khó |
|---|---:|---:|---:|
| B1 |9,58 [6,15, 13,78]|10,76 [7,57, 14,30]|−1,18 [−2,79, 0,46]|
| Z |9,35 [6,11, 12,98]|11,16 [7,91, 14,75]|−1,80 [−3,08, −0,58]|

Bác bỏ giả thuyết attention gốc gây hại ròng cho bản khó so với U. Cũng bác bỏ dự đoán bản dễ được lợi hơn. Trên Z, chênh AP giữa hai bản giảm rõ. Các cột C trong bảng gốc chỉ để tham khảo vì điều kiện xét tiếp không đạt. Không suy ra attention gốc tối ưu. Đổi độ sâu như [phép đo trước](role_crosswrite.md) thay cả dòng residual, cách đọc và đặc trưng được đọc. Chỉ riêng thay phân bố trọng số attention không giải thích được xu hướng ở đó.
