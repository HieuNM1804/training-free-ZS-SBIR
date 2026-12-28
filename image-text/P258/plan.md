# P258 · Đọc trạng thái patch ở độ sâu khác nhau

P236 cho thấy nhóm AP dưới 20 hiếm khi gọi đúng tên. Có thể bằng chứng đã xuất hiện ở các patch trước block 11 rồi bị cập nhật cuối làm suy yếu. Kiểm định bằng thay 49 trạng thái đầu vào attention cuối của sketch bằng trạng thái đã có sau các block 10, 9, 8, 7, 6. Giữ CLS sau 11, query cố định, MLP, LayerNorm, photo, text 32.875 và β 90. Dùng 40 sketch mỗi lớp seed 42. Các đối chứng chấm riêng trong cùng một lượt ảnh. Chỉ lưu ID 10 từ đầu trong evaluator cho phân tích sau xếp hạng.

Đo AP chính, sửa và phá cặp, nhóm khó có AP Route dưới 20, tỷ lệ tên đúng trước và sau. Ưu tiên kề 10 so 11. Ngưỡng +1,5 và CI lớp ghép dương cả hai. Cực đại hậu nghiệm qua các độ sâu chỉ để ước tính dư địa. Không suy từ thất bại của đầu đọc block 12 rằng các tầng trước không có thông tin. Đây là chẩn đoán, chưa phải đóng góp.
