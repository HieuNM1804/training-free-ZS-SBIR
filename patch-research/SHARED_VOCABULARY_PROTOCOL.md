# Có cần biết sketch thuộc lớp nào khi lọc từ?

Hậu kiểm có nhãn nối [P306](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P306/README.md) và [chẩn đoán nhóm từ](WEAK_COALITION_RESULTS.md). Từ nửa A lấy tất cả từ đạt ≥50 AP ở ít nhất một lớp. Giữ cùng tập cho mọi sketch, đo trên B, đảo chiều. So P376 cùng nửa, cắt trực tiếp, chuẩn hóa lại photo, bỏ mọi tên lớp, tráo ID, và chỉ giữ từ đạt cho lớp đúng. Đo thêm tác dụng khi gộp từ theo lớp có AP cao nhất.

Chỉ ưu tiên lọc chung nếu hơn P376 ≥5 cả hai split. Nếu chỉ gộp theo lớp đạt, kiểm tra liệu quan hệ giữa từ có đủ thông tin. Không dùng các bảng này để truy hồi.
