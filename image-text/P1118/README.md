# P1118 | Ảnh của lớp bị gọi nhầm có thắng ảnh đúng?

Trên 44 / 53 ca trùng tên sai, trong các cặp ảnh nguồn được lấy mẫu khác nguồn truy vấn, ảnh lớp nhầm thắng lớp đúng 84,46% / 78,01% với P376 và 82,08% / 76,47% với FP.

Hậu kiểm trên P1117. Dùng 100 trừ AUC từng sketch từ P1095, lấy trung bình hai nửa, hòa tính một nửa. So với tráo tên sai trong lớp ở nhóm đủ điều kiện, chênh +30,41 / +20,50 điểm phần trăm ở P376 và +28,49 / +14,74 ở FP. Điểm thắng là tỷ lệ trung bình trên truy vấn. Chỉ đo giữa hai lớp trên ảnh nguồn khác trong mẫu. Không tương đương mAP hay tỷ lệ lỗi toàn gallery. Cả hai phương pháp cùng tham gia chọn nhóm nên chưa suy ra cơ chế gây lỗi. Không dùng nhãn hoặc quan hệ nguồn khi suy luận. Chạy audit.py từ P1095, P1111, P1117. Seed 42.
