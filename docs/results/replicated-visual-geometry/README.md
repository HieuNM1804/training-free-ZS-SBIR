# Đối chứng ghép hai cách đọc thị giác từ photo seen

Trên pilot hai split Sketchy, ghép CLS và thông điệp patch từ các ảnh seen lân cận làm giảm điểm so với chuẩn hóa trực tiếp vector patch. Giữ lại kết quả âm để tránh chọn phương pháp theo riêng đối chứng tráo cặp.

| Cách đọc | Ext-1 ảnh–ảnh | Ext-2 ảnh–ảnh | Ext-1 B1 + ảnh | Ext-2 B1 + ảnh | Ext-1 có đồng thuận từ | Ext-2 có đồng thuận từ |
|---|---:|---:|---:|---:|---:|---:|
| CLS gốc | 30,20 | 36,11 | 62,54 | 66,63 | 73,76 | 72,79 |
| Patch chuẩn hóa | 65,72 | 65,78 | 68,89 | 69,67 | 75,87 | 73,88 |
| CLS và patch cùng ảnh | 63,98 | 62,72 | 67,34 | 68,11 | 75,17 | 73,06 |
| Cùng ảnh, khớp trọng số của từng mốc | 64,05 | 62,82 | 67,33 | 68,11 | 75,17 | 73,05 |
| Hai ảnh seen lân cận | 60,42 | 58,98 | 66,21 | 66,44 | 74,70 | 72,66 |
| Tráo vector patch giữa các mốc | 52,02 | 55,33 | 64,90 | 66,45 | 74,26 | 72,82 |

Mỗi ảnh có hai vector chuẩn hóa theo hiệp phương sai có cộng ridge của 4.096 mốc photo seen. Giữa hai dòng mốc khác nhau, trọng số là phần dương của cosine CLS đã chuẩn hóa. Trừ tích hai trung bình theo trọng số khỏi moment chéo CLS–patch để lấy hiệp phương sai. Phân rã SVD cho hai hệ trục, nhân tọa độ ở từng hệ với căn bậc hai giá trị kỳ dị rồi cộng hai vector và chuẩn hóa. Mỗi ảnh test dùng cùng hệ trục cố định. Trọng số đường chéo bằng 0 chỉ tránh ghép một dòng với chính nó trong phép ước lượng. Mọi dòng ảnh, kể cả bản trùng nội dung, có mặt trong dữ liệu.

Cột B1 + ảnh dùng 0,75 cosine B1 và 0,25 cosine ảnh. Cột có đồng thuận từ dùng tích vô hướng hai phân bố từ nhân trung bình của cosine B1 đối ngẫu và cosine ảnh. Cả hai dùng B1 k = 601, β = 10. B1 thuần đạt 64,20 / 67,38. Khoảng bootstrap 95% theo lớp của thay đổi so với patch chuẩn hóa ở cột có đồng thuận từ là [−2,31, −0,32] và [−2,85, +0,16] điểm.

Chạy trên hai T4, seed 42, 800 và 672 sketch, 17.100 và 12.552 photo. Các tệp JSON lưu nguồn, độ lệch B1, thông số và SHA-256 của ma trận điểm từng truy vấn. Dùng nhánh `research/replicated-visual-geometry` từ `695a7b8`. [Ext-1](results/sketchy_1.json) · [Ext-2](results/sketchy_2.json) · [Kiểm tra dữ liệu gốc](results-standard-rows/original-rows-audit.json) · [Mã](../../../tf_sbir/replicated_visual_geometry.py)
