# Kết quả phép thử biến dạng ở block 11

**Hạ ưu tiên ứng viên 1.** Dự đoán ban đầu rằng biến dạng lớn gây hại cho cả hai vai trò của ảnh không được ủng hộ. Đã kiểm tra 17.100 photo. Sai số đầu đọc so với cache bằng 0. Hai cách quy chi phí đều tái lập mAP trước 68,205096 và sau 69,158983.

Mỗi số là chênh lệch thay đổi chi phí của ảnh biến đổi nhiều trừ ảnh biến đổi ít, theo % chi phí trước block bình quân của lớp. Dương là tệ hơn. Đây không phải điểm mAP. Bootstrap 5.000 lần theo lớp photo, điều kiện trên hai nửa truy vấn đã chia. Hai vai trò tính trên các cặp ghép riêng, không lấy tổng hoặc hiệu giữa các cột.

| Đại lượng | Photo đúng lớp | Photo sai lớp |
|---|---:|---:|
| Biến dạng sau chuẩn hóa tỷ lệ | +0,78 [−0,32, +2,01] | −8,80 [−12,85, −4,75] |
| Độ đổi tỷ lệ | +0,75 [−0,13, +1,77] | −10,31 [−14,31, −6,13] |
| Độ dịch tâm | −0,15 [−0,71, +0,40] | −3,48 [−6,31, −0,75] |

**Đối chứng bổ sung sau khi thấy kết quả.** Ghép trong cùng tứ phân vị của từng đại lượng còn lại, sau đó theo độ khó như [kế hoạch](geometry-plan.md). Với biến dạng, 16.912 dòng photo tham gia ghép. Các dòng lẻ chỉ không có cặp đối chứng. Mọi ảnh vẫn nằm trong gallery. Chênh lệch là +1,42 [0,51, 2,45] khi ảnh đúng và −2,74 [−4,87, −0,36] khi ảnh sai. Tác động có dấu ngược nhau ở cả hai lượt đổi nửa. Hiệu ứng tỷ lệ ở ảnh sai vẫn là −5,99 [−9,18, −2,64]. Không suy ra quan hệ nhân quả. Kiểm soát theo khoảng tứ phân vị vẫn có sai khác trong khoảng và các so sánh bổ sung chưa hiệu chỉnh đa kiểm định.

Có thể việc ép đẳng cự toàn ảnh sẽ làm mất khả năng hạ hạng các photo sai. Chưa dùng phép can thiệp để đo điều này. Không coi hướng 1 đã chạy hoặc trượt MVP. [Số liệu](geometry.txt) và [theo lớp](geometry-conditional.csv). Tái lập từ gốc worktree bằng `python -m experiments.ext1_pair_replay.geometry_report`. Hai nguồn dữ liệu do `distortion.py` và `costs.py` tạo trên Kaggle với cùng cache dùng cho phân tích phát lại.
