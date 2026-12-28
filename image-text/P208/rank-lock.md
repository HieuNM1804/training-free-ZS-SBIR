# P208 · Tách đồng thuận thứ hạng khỏi danh tính đối thủ

Khóa thêm lúc 2026-12-26T15:13:55.585999. Đã xem điểm 3.200 sketch đầu thuộc sáu lớp của P208. Không dùng tám lớp đầu cho dự đoán mới. Dùng ID lớp 8 đến 24, 9.459 sketch. Đây là kiểm tra nội bộ trên Ext-1 đã dùng trước. Không thay tiêu chí hoặc chọn lại ứng viên.

Gọi r là hạng tệ hơn từ 1 của hai cách đọc và m là số đối thủ ở trên trong ít nhất một bảng. r ≤ m+1 ≤ 2r−1. Tỉ số trọng số trước chuẩn hóa giữa Joint và Ranks nằm trong [1/2,1]. Hai vector cùng ảnh có cosine ít nhất 2√2/3. Với r=1 hai trọng số trùng. Điều này giới hạn phần biểu diễn có thể do danh tính đối thủ nhưng không bảo đảm thứ hạng tương đương.

Dự đoán phụ A là Ranks hơn Best202 và Profile về AP, cận dưới ghép 95% dương cho cả hai, tăng ít nhất 12/17 lớp mỗi phép so. Dự đoán phụ B là lợi ích mAP của nhận diện đối thủ Joint trừ Ranks nhỏ hơn 0,5 điểm. Đòi cận trên 95% dưới 0,5. Chỉ gọi tương đương thực dụng khi cả khoảng nằm trong (−0,5,0,5). Báo cả bốn cạnh thay từng phía, tương tác, cặp sửa và hỏng, top 200. Bootstrap cụm lớp, 10.000 lượt, seed 42. Nếu chỉ B đúng, không nhận là xác nhận A hoặc lợi ích của thứ tự. Không dùng để tạo biến thể cứu P208.
