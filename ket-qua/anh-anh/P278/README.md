# P278 · Một từ gợi bao nhiêu chủ thể khác nhau khi chuyển miền?

P276 Ext-2 cho thấy mất tên đúng có xác suất nhỏ đã rất tốn kém. P274 cho thấy cột hiếm vẫn chỉ đúng nhóm ảnh trên nửa khác. Giả thuyết là một liên tưởng có thể xuất hiện do rất nhiều chủ thể khác nhau, trong khi tên ít nổi bật nhưng đặc hiệu có thể giữ bằng chứng. Xét kênh văn bản cố định C_ij = softmax_j(90 A_i·B_j) với A_i câu drawing, B_j câu photo. Loại i=j trước softmax để cùng token không tự giải thích. Cho prior đều trên chủ thể và chuẩn hóa cột được R_ij = C_ij / sum_k C_kj. Số chủ thể hiệu dụng N_j=1/sum_i R_ij². Thay không gian biểu diễn sketch bằng q_j/N_j rồi chuẩn hóa L1. Giữ toàn bộ từ, ảnh photo nguyên vẹn, tích vô hướng như cũ. Không đọc ảnh khác. Không có tham số mới. Các xác suất ở đây là mô hình liên tưởng chữ, không đồng nhất với tần suất thật trong gallery.

Đối chứng bắt buộc là tráo hệ số, cho phép tự giải thích, thay N bởi tần suất nhận tổng cộng và chỉ dùng cùng miền drawing. Chỉ giữ nếu hơn Route tối thiểu 1,5 và CI95 lớp dương trên cả hai, thắng tráo, vượt hiệu chỉnh tần suất thông thường và cải thiện nhóm trượt tên ngoài 32. Nếu thất bại không đổi nhiệt độ hoặc lật dấu. Kế thừa xác suất CLIP và chỉ số tập trung bậc hai. Chưa xác lập novelty. Phân biệt P240 dự báo theo các từ lân cận của mỗi sketch và P271 ngưỡng chủ thể với chữ viết. Cần đặc biệt kiểm tra độ tập trung có thực sự dự đoán AP từng cột hay không. 40 sketch/lớp.

## Tổng kết

Bác bỏ vì Ext-2 giảm 1,323 so với Route. Không đổi nhiệt độ để cứu. Xem scores.csv.
