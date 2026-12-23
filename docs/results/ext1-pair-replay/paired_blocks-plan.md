# Tương tác giữa hai khối chéo của sketch và photo

Chẩn đoán trên Sketchy Ext‑1 sau blockprobe. Cố định cùng phép căn có dấu cho moment và vector toàn ảnh mỗi miền. Với X là moment đã chuẩn hóa, p là trục toàn ảnh và P = ppᵀ, D(X) = PXP + (I−P)X(I−P). Giữ nguyên D không chuẩn hóa để phân rã cộng được trên ma trận. Trên sketch, nhân với hằng số dương sau tách không làm thay đổi AP ở số học chính xác.

Dùng bốn ô của thiết kế nhân tố XX, XD, DX, DD, ký tự đầu là sketch. Dùng thêm XP và DP, tương ứng photo chỉ giữ trục toàn ảnh, để đối chiếu. Đo thay đổi AP khi bỏ khối chéo ở sketch với ba kiểu photo, và ở photo với cả hai kiểu sketch. Hiệu hai thay đổi tại XX loại tác động của việc so sánh trên hai baseline khác nhau. Tương tác bằng DD − DX − XD + XX. AP không tuyến tính nên không gán tương tác AP trực tiếp cho tích vô hướng của hai khối chéo. Kiểm tra AP và P@100 của XX, XD, XP với blockprobe.

Chỉ gọi bất đối xứng khi cận dưới của XD trừ DX dương trên bootstrap và chiều tăng phía photo lặp lại khi giữ sketch D. Chỉ gọi trái dấu khi DX trừ XX có cận trên âm và XD trừ XX có cận dưới dương. Kiểm tra riêng hiệu DP trừ XP. Ghép cặp 25 lớp, 5.000 mẫu seed 42, cùng thứ tự 14.179 truy vấn và 17.100 ảnh. Không thay đổi split, không xóa ảnh trùng. Các cột này là đối chứng hậu nghiệm, không chọn cột làm phương pháp hoặc chỉnh hệ số.
