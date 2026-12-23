# Khi chính photo dễ gây nhầm trở thành đáp án đúng

[Kiểm tra hướng từ checkpoint](radial_axis.md) · [MVP đã loại](weight_null.md) · [Trần của hai bảng xếp hạng](weight_cross.md)

18/12/2026, Sketchy Ext‑1 phát triển, `research/radial-patch-moment` tại `e04f01ef`, Tesla T4. [Kế hoạch](radial_positive-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_positive.py) · [Dữ liệu](radial_positive.npz) · [Tái lập](../../../experiments/ext1_pair_replay/radial_positive_report.py) · [Kết quả](radial_positive.txt)

Giữ cặp photo từ [so sánh ưu tiên trong lớp](radial_roles.md). Đo trên truy vấn cùng lớp photo. Mỗi số là thay đổi từ F sang R, đơn vị điểm phần trăm. Cân đều 25 lớp photo, 5.000 bootstrap lớp seed 42. AP từng truy vấn khớp phép đo trước, trung bình precision có trọng số khớp mAP 69,159 và 72,526.

| Ảnh bị giảm ưu tiên ở truy vấn khác lớp | Tỷ lệ thắng ảnh sai | Precision tại hạng ảnh đúng |
|---|---:|---:|
| Giảm nhiều hơn | +0,583 | +3,231 |
| Giảm ít hơn | +1,316 | +3,473 |
| Chênh giữa hai phía | −0,733 [−0,994, −0,512] | −0,241 [−0,510, +0,003] |

Phía giảm nhiều tăng ít hơn về tỷ lệ thắng ảnh sai ở 25/25 lớp. Cận trên của chênh precision vẫn chứa 0. Không đạt tiêu chí kết luận thiệt hại tương đối trên cả hai chỉ số. Cả hai nhóm đều tăng trung bình. Mức thay đổi ưu tiên nội lớp không thể thay thế phép đo AP. Nhãn chỉ dùng để chẩn đoán, không điều chỉnh điểm hay chọn ảnh khi truy hồi.
