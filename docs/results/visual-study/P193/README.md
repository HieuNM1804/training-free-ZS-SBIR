# P193 · Đổi bản vẽ cùng nguồn chủ yếu thay đổi điểm chung của lớp đúng

Trong các lỗi sâu chung với bốn cách đọc được sửa ở Psham khi thay bản vẽ, tăng điểm tương đối của lớp đúng đóng góp 64,45% [54,83, 71,37] mức tăng biên cosine. Khi xét cả các lỗi còn sai, con số này là 61,74% [51,84, 69,05]. Đây là tỷ lệ có dấu của tổng thay đổi biên, không chuyển đổi thành số điểm mAP. Chỉ phân tích sau khi chấm trên Ext‑1.

|Hạng mục|Cặp sửa ở Psham|Tất cả lỗi chung đủ điều kiện|
|---|---:|---:|
|Cả lớp đúng tăng tương đối|64,45%|61,74%|
|Lớp gây nhầm giảm tương đối|21,31%|23,60%|
|Phần riêng ảnh đúng|5,29%|5,02%|
|Phần riêng ảnh sai|8,95%|9,64%|

H1, H2 và H4 đạt. H3 trượt. Phần lớp đúng đủ bù biên âm trong 70,85% trọng số các lần sửa, cần trong 41,05%, vừa cần vừa đủ trong 34,79% [29,64, 39,63]. Hai lượt lấy mẫu cho tỷ lệ cuối là 35,13 và 34,45%. Tham chiếu là trung bình đều của 23 lớp còn lại. Chọn lỗi chung ban đầu vẫn có thể gây hồi quy về trung bình. Thay bản vẽ cũng thay chi tiết hình. Các con số chưa xác định nguyên nhân trong encoder.

Dùng audit.py ở thư mục image của P166 trên Kaggle, rồi check.py tại workspace với agg.npz của P184. Sai số tái lập AP tối đa 1,96×10⁻⁷. Khớp mỗi lớp và hai seed với trọng số lỗi sâu đủ điều kiện và được sửa ở P184. [Kế hoạch](plan.md) · [Số liệu](decision.json).
