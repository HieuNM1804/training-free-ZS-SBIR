# P292 · Tách khả năng gọi tên khỏi khả năng truy hồi

Đọc trực tiếp trước MLP cuối khôi phục nhiều tên đúng trong top 5, nhưng không cứu truy vấn hạng ngoài 512. Đo trên toàn bộ P290 xem bước này có thực sự cải thiện AP khi mỗi photo vẫn là DD. Đối chứng là cùng phép tính qua CLS gốc và tái tạo DD, giữ nguyên β=90. Dùng kiểm tra sau chấm, tính độ lệch so với P288, tỷ lệ/vị trí thay đổi tên, tác động AP theo nhóm. Không triển khai như method nếu thay đổi chưa đủ +1,5 điểm ở cả hai tập và CI95 dương. Không dùng thay đổi tên trên tập con để chọn đường đi khi truy hồi.
