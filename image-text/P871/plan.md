# P871 · Nội dung CLS hay lượng attention dành cho patch?

P867 và P870 cho thấy bỏ self-attention của CLS có tương tác với từ điển. P242 giữ xác suất tự đọc khi đổi query. P454 tách hai hạng ở đường CLS → patch trong block 1–11. Lần này chỉ can thiệp CLS → CLS ở block 12. Giữ nguyên residual, bias và MLP. Theo Chew et al., Is CLIP Cross-Eyed? §5.2, N49 là đối chứng đã có. Không xem thao tác này là đóng góp mới.

Với mỗi head, g là xác suất self, C là value CLS trước bias, M là value kỳ vọng có điều kiện trên 49 patch. CLS nhận (1−g)M + gC. Có 4 trạng thái trước bias gồm N50 ban đầu, bỏ gC, bù gM, N49 làm cả hai. Cộng gM riêng là can thiệp chẩn đoán không bảo toàn khối lượng. Tách hiệu ứng bằng trung bình hai thứ tự. So thêm đường thay query trước với F50, F49. Phân biệt cơ chế bằng hiệu của hai hiệu ứng giữa từ điển, yêu cầu CI ghép lớp 95% loại 0 ở cả hai split mới chọn một hạng chính. Quan sát đảo dấu, không giả định có một thành phần luôn xấu.

P630, 1.000 / 840 sketch, gallery đủ bản trùng. β90, drawing hai phía, hai từ điển 601 / 32.875 chấm tách biệt như P867. So P867, DD và P376, kiểm tra sai số mAP dưới 0,01. KD-SBIR, 10.000 lượt ghép cụm lớp seed 42. Nếu ghi thống kê head, chỉ lưu các thành phần riêng từng ảnh để kiểm tra cơ chế. Không đọc mẫu tham chiếu, không nối ảnh qua nhãn.
