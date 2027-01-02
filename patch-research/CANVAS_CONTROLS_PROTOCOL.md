# Màu giấy hay đáp ứng có sẵn của CLIP?

[Phân rã](CANVAS_SOURCE_RESULTS.md) ủng hộ trừ thành phần theo hướng. Giữ [phép chiếu](CANVAS_SOURCE_PROTOCOL.md) ở tử số của FP. Tạo từng cơ sở 50 chiều độc lập từ trắng, đen, xám 128, chỉ vị trí (đầu ra conv bằng 0), ảnh nhiễu RGB đều và hoán vị 512 kênh của cơ sở trắng. Hai đối chứng ngẫu nhiên dùng seed 42. Tất cả cố định trước truy vấn.

Đo tr(P₁P₂)/50 và mAP. Chỉ giữ giả thuyết đặc thù giấy khi trắng thắng đen, xám và vị trí với cận dưới CI95 ghép lớp dương ở cả hai split. Nếu nhiễu cũng tăng và chưa có bằng chứng đặc thù, dừng giải thích bằng nền giấy. Chấm lại FP và P376.
