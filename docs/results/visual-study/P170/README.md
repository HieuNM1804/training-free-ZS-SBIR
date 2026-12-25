# P170 · Biến thiên nội dung và cách chọn patch ở sketch

Trên cùng ảnh nguồn, Vd chiếm 82.226 [80.776, 83.640]% biến thiên biên đúng của FP khi ghép theo vị trí. K chiếm 17.774 [16.360, 19.224]%. Dưới hoán vị vị trí chung của key và value trong từng ảnh, biểu diễn của chính ảnh giữ nguyên. K kỳ vọng tăng thành 35.057 [33.087, 37.135]%. Chênh K là -17.284 [-18.802, -16.027] điểm phần trăm. H1 và H2 đạt. Cách quy trách nhiệm phụ thuộc ghép vị trí nên chưa nhận diện được phần lỗi do attention gây ra.

H3 trượt. Trung bình patch chỉ chiếm 29.886 [25.730, 33.825]%. H4 đạt. Biên của trung bình patch cùng chiều AP ở 74.593 [72.400, 76.810]% cặp đủ dữ liệu. Không dùng số này làm mAP hoặc lý do loại bỏ trung bình. Bước tiếp theo cần tách phần thay đổi chung của value khỏi thay đổi giá trị chọn lọc trước khi thay cơ chế.

Đã kiểm tra 14.179 sketch, 17.100 photo, điểm FP khớp chính xác từng ID, sai số phân rã tối đa 4.37e-08. Phương sai khớp P169 ở 25 lớp. Giữ mọi photo trùng. 2.499 nguồn có nhiều bản vẽ. Lượt đầu GPU bị ẩn, dừng trước chấm. Đã sửa tên biến và cấu hình thiết bị, dùng lock-b.json, giữ nguyên kế hoạch. [Khóa](plan.md) · [CI95](decision.json).
