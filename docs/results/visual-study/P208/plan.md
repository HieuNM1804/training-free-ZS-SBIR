# P208 · Một từ có thắng cùng các đối thủ sau khi cộng CLS?

Khóa lúc 2026-12-26T12:22:36.406382. Ext-1 phát triển, chưa mở Ext-2 hoặc TU. P109 xác nhận tương tác CLS và cách đọc patch. P205 xác nhận sai lệch khoảng cách từ khi giữ thứ tự. Đã xem kết quả dở của P206 trên vài lớp. P206 chưa xác nhận giả thuyết và không dùng để chọn tham số. Kiểm tra xem sự đồng thuận về đối thủ còn cung cấp tín hiệu khi bỏ độ lớn logit.

Joint là ứng viên duy nhất. Mỗi ảnh dùng một lần chạy CLIP ViT-B/32, cùng một truy vấn cố định trên 49 patch. Đọc token trước và sau đường cộng CLS, MLP cùng các bias như P202. Cùng 32.875 token và hai tiền tố miền cũ. Với từ i, m là số từ khác xếp trên i ở ít nhất một trong hai cách đọc. Xếp giảm, hòa theo ID từ. Vector ảnh tỉ lệ nghịch căn của (m+1)(m+2), chuẩn hóa L2 rồi tính một cosine. Công thức tích phân xác suất thắng đồng thời trên mọi kích thước tập con. Không lấy mẫu, thay pixel hay chọn k. Không điểm phụ, không nhãn, không cập nhật theo gallery.

Ranks giả sử hai tập đối thủ lồng nhau nên m bằng hạng kém hơn trừ một. Profile gán đúng dãy độ lớn Joint cho thứ tự Best202. OnlyQ, OnlyP và hậu tố Q, P thay một phía so với Best202. JointRanks và RanksJoint thay đối chứng theo từng phía. Đo bằng KD-SBIR gốc. Lưu thay đổi ở điểm hòa. Kiểm tra 9 hàng chung với P203 và bốn chỉ số mỗi sketch phải khớp.

Loại nếu Joint không tăng ít nhất 2 điểm mAP so với cả Best202 và Psham. Với từng đối chứng Best202, Ranks và Profile đòi cận dưới CI95 mAP dương, tăng ít nhất 17/25 lớp, cặp sửa vượt hỏng, tăng hits200, biên đúng sai trung bình và tỷ trọng lỗi khó chung CLIP và FP được sửa sau hạng 1.000. Bootstrap ghép lớp 10.000, seed 42. Báo riêng ảnh nguồn. Không chỉnh để cứu kết quả âm.
