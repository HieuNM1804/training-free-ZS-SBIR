# P177 · Chênh lệch số cặp và trọng số AP trên cùng photo

Khóa 2026-12-25T20:00:24.257457. Chỉ Ext‑1 phát triển. C của P176 dương hơn 1,296 điểm trên photo so sketch. Kiểm tra liệu có thể quy chủ yếu cho độ nhạy của AP với hạng. Chạy nguyên mã P176, chỉ thay phép đo sau khi nhận điểm. Không dùng nhãn khi trích xuất. Cùng 14.179 sketch, giữ 17.100 ảnh. Đối chiếu từng hàng P176, giữ KD kể cả thứ tự hòa.

Với một ảnh đúng cụ thể, đặt n là số ảnh sai đứng trước, r là hạng. Tổn thất AP của nó là n/r chia số ảnh đúng. I(X)=Xatt−Xdir−Xscale+XNP theo từng phía. C = −I(n/r). Cố định R bằng hạng trung bình của chính photo qua bảy cấu hình NP và dir,scale,att ở hai phía. Phần do số cặp K = −I(n)/R. Phần do thay đổi trọng số W = C−K. Tổng chính xác ở từng ID. Đo thêm cùng công thức khi R tính riêng trên bốn cấu hình của một phía. Không suy ra nhân quả ngoài cách chia này.

H1 chênh photo trừ sketch của W > K. H2 kết luận giữ khi tách R theo phía. H3 chênh K dương. H4 chênh K lớn hơn ở ảnh sau hạng 1.000 của NP so với phần còn lại. Áp dụng CI95 ghép 25 lớp 10.000 lần seed 42, xét từng dự đoán. Nếu trượt H1 hay H2 thì bỏ diễn giải phụ thuộc chủ yếu vào trọng số AP. Không chọn phương pháp từ các đối chứng. Theo P176 giữ mọi sai khác số học khi đảo gallery.
