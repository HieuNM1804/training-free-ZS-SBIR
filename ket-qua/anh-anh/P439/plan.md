# P439 · Lỗi chung bắt buộc của bốn danh sách P376

Dùng nhãn để chẩn đoán sau xếp hạng. P406 đã giới hạn khả năng chọn một trong bốn đầu ra. Bây giờ xét mọi thứ tự bảo toàn từng cặp có cùng thứ tự trên bốn danh sách KD P376. Phải giữ cả thứ tự hòa đã phân xử của KD. Không áp dụng cho quy tắc thay thế xử lý hòa hoặc biểu diễn khác. Không thiết kế reranking để sử dụng lúc suy luận.

Cho ảnh đúng p, c(p) đếm ảnh sai đứng trước p trong cả bốn danh sách. f(p) đếm ảnh sai đứng trước p ở ít nhất một danh sách. Sắp từng dãy tăng riêng. Số ảnh sai đứng trước ảnh đúng thứ i thuộc [c_i,f_i] vì từng ảnh đúng đứng sau một số ảnh sai trong đoạn tương ứng và sắp tăng bảo toàn bất đẳng thức. Precision tại lần trúng i không vượt i/(i+c_i). Với Ext-1 lấy trung bình trên tất cả lần trúng. Với Ext-2 số hit top 200 ít nhất bằng số i có i+f_i ≤ 200 và nhiều nhất bằng số i có i+c_i ≤ 200. Lấy lớn nhất của trung bình tiền tố trong đoạn hợp lệ, trả 0 nếu cận trên số hit bằng 0. Đây là cận lạc quan, có thể không đạt được.

Tính trên toàn bộ hai split, kiểm tra các AP P376, kiểm tra cận chứa cả bốn AP và số hit. Thử nghiệm vét cạn trên ví dụ nhỏ. Bootstrap cặp theo lớp 10.000 lần seed 42. Nếu một split có cận dưới 80 loại hướng giữ đồng thuận bốn danh sách. Nếu không, chỉ báo phần mất bắt buộc. Không động TU, không thay photo, không ghép hay loại bản trùng.
