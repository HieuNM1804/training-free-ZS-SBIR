# P1113 | Phân rã phần mAP mất trên mẫu P1078

P376 đạt 76,01 / 76,55 trên mẫu. Chỉ ảnh nguồn đúng ở 137 / 136 truy vấn, AP trung bình 18,62 / 25,41. Nhóm này chiếm 46,47% / 51,51% tổng thiếu hụt so với 100, tính cả lớp không ánh xạ được trong mẫu số. Nhóm cùng đúng còn chiếm 44,36% / 26,78%. Các tỷ lệ mô tả vị trí lỗi, chưa dự báo số điểm có thể khôi phục.

Hậu kiểm có nhãn trên 1.000 / 840 sketch, mỗi nguồn một bản vẽ. Bootstrap theo lớp 10.000 lượt seed 42. Chạy audit.py từ dữ liệu P1111, P1028, P1108. Tên lớp và ảnh nguồn chỉ dùng kiểm tra sau chấm. Xem plan.md và summary.csv.
