# P1114 | Có thể sửa đồng loạt bằng độ bù từ vựng không?

Với 89/137 và 82/136 ca ảnh nguồn đúng nhưng sketch sai, mọi phép cộng cố định theo từ sửa được từng ca đều làm hỏng ít nhất một sketch đang đúng. Cho phép hòa điểm. Chỉ có 56 / 56 cặp xung đột trực tiếp rời nhau, dưới ngưỡng 50% đặt trước. Không suy ra trần mAP.

Dữ liệu P1112 và P1113, nhãn chỉ dùng hậu kiểm. Với cosine s và độ bù b, giữ đúng một sketch lớp r buộc b[y] − b[r] ≤ s[r] − s[y] với mọi tên y đã ánh xạ. Lấy biên nhỏ nhất qua các sketch đúng lớp r rồi cộng các ràng buộc dọc đường đi ngắn nhất r → y. Nếu mức tăng cần thiết cho sketch sai lớp y vượt biên này, không tồn tại độ bù chung giữ đúng mọi ca cũ. Dịch vector đã chuẩn hóa bằng một vector chung cũng thuộc họ này khi chỉ xét thứ tự từ.

Chạy audit.py với dữ liệu P1111, P1028 và P1108. verify.py dùng scipy.optimize.linprog độc lập trên 273 trường hợp, kể cả khi cho phép hòa. Khi chừa biên 0,001 cosine còn 86 / 81 ca. Các mâu thuẫn có thể trùng sketch bị hại. Ghép cặp rời chỉ chứng minh tối thiểu 56 lỗi mỗi split trong hai nhóm đang xét. Không đạt điều kiện loại toàn bộ hướng ở plan.md. Không kiểm tra cơ chế phụ thuộc từng ảnh hay xếp hạng trên toàn từ điển.
