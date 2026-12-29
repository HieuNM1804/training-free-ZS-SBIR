# P669 · Tách thứ tự từ và phân bố xác suất

Giữ nguyên 32.875 tọa độ, cùng query DD và hai cách đọc photo. Đổi riêng thứ tự các từ hoặc dãy xác suất đã sắp, cùng một ảnh. Tính trung bình đóng góp theo cả hai thứ tự can thiệp. Trọng số lỗi lấy từ [P668](../P664/README.md), chỉ sau khi đã chấm điểm.

Phần thứ tự từ đóng góp 0,497 / 0,549 và dãy xác suất đóng góp 0,611 / 0,628 vào chênh log điểm đặc hiệu theo lớp. Chênh giữa hai đóng góp là −0,114 [−0,331, 0,048] và −0,079 [−0,202, 0,065]. Không đủ căn cứ kết luận thành phần nào lớn hơn. Bootstrap theo lớp truy vấn, 10.000 lượt, seed 42.

Với 1.000 / 840 truy vấn trên đủ gallery, đổi riêng thứ tự từ đạt 77,150 / 72,483. Đổi riêng dãy xác suất đạt 75,870 / 71,947. DD đạt 76,423 / 74,508. Loại cả hai. [Kế hoạch](plan.md) · [Phân rã](results669.csv) · [Điểm](map669.csv). Chạy lại `python -B report669.py` từ hai tệp NPZ và P664, P662. Không chấm TU.
