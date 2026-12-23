# Tách hai phía quanh attention 12

22/12/2026 · [Đăng ký](role_crosswrite-plan.md) · [Ứng viên sketch](../../../experiments/ext1_pair_replay/role_bcrosswrite.py) · [Photo](../../../experiments/ext1_pair_replay/role_ncrosswrite.py) · [Báo cáo CPU](../../../experiments/ext1_pair_replay/role_crosswrite_report.py) · [Số liệu](role_crosswrite.txt).

Cùng 35.852 cặp trong 2.499 nguồn, xác định chiều theo khả năng tìm sketch thuộc nguồn khác sau block 10. Đọc CLS trước và sau attention 12 ở từng phía. Đo mức chênh dễ trừ khó thay đổi khi dùng ứng viên photo thay cho sketch của chính vật thể đó. Đơn vị điểm phần trăm, bootstrap 25 lớp ghép cặp 5.000 lượt. Chỉ là chẩn đoán.

| Đóng góp | AP | Xác suất đúng vượt sai |
|---|---:|---:|
| Truy vấn, trung bình hai thứ tự |4,53 [2,82, 6,26]|2,85 [1,86, 3,94]|
| Ứng viên, trung bình hai thứ tự |3,66 [2,39, 5,00]|0,58 [−0,07, 1,24]|
| Truy vấn khi ứng viên đã qua attention |0,99 [−1,20, 3,11]|3,49 [2,33, 4,84]|
| Tương tác |−7,09 [−9,29, −4,92]|1,28 [0,27, 2,30]|

Vượt phép thử trung bình đã đăng ký, nhưng AP không chắc chắn khi cố định ứng viên đã qua attention. Đổi chỗ đọc có thể gây bất tương thích giữa độ sâu của hai phía. Cần can thiệp ngay tại attention, giữ nguyên decoder và độ sâu của hai phía. Chênh lệch lớn hơn có thể do bản dễ hưởng lợi nhiều hơn, không chứng minh bản khó bị hại. Các số này không phải gain retrieval.
