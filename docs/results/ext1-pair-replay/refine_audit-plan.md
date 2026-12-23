# Kiểm tra sau khi đo 78,014 trên tập phát triển

Ext‑1 duy nhất, research/lexical-refinement-invariance, e04f01ef, T4. Kiểm tra hậu nghiệm. Giữ nguyên [bản chấm ban đầu](refine_measure.txt). Tất cả các đối chứng dùng cùng vector ảnh CLIP và gallery đầy đủ.

1. Tái chạy B1 theo cùng thuật toán trên từ điển hợp để kiểm soát số tên. Khóa β=30. So cả hai cách hiểu của k=601 ở mốc cũ, giữ 601 và giữ toàn bộ. Giữ hai kết quả. Kiểm tra lại với 601 tên ban đầu. Không tối ưu k. Đo sự thay đổi khi cấp cùng tài nguyên cho baseline.
2. Bỏ hệ số vô hướng của z bằng chuẩn tổng 1. Ta thu được đúng softmax(logit + log μ / 2). Khi đó tử số của kernel giữa hai ảnh giữ nguyên, chỉ thay chuẩn hóa. Với một sketch cố định chỉ có chuẩn hóa trên photo tác động tới thứ tự. Nếu CI95 của hiệu với đối chứng này chứa 0, không thể tuyên bố chuẩn hóa theo bằng chứng là cần thiết. Tính AP và cận đồng hạng. Nếu độ làm tròn đáng kể thì kết luận dựa trên cả khoảng đó.
3. Đối chứng âm dùng một hoán vị ngẫu nhiên cố định seed 42 của khối lượng μ trong cùng không gian tọa độ. Giữ nguyên hai kích thước và mọi tên. Nếu CI95 của chênh với đối chứng này chứa 0, hạ mức kết luận về vai trò phân nhóm ngữ nghĩa. Một hoán vị chỉ là kiểm tra âm tối thiểu.
4. Phân tích cơ chế qua tần suất xuất hiện top 1 theo từng miền và khả năng phân biệt trong lớp của ảnh gốc. Các nhãn chỉ dùng sau khi đã cố định điểm của các ảnh. So có ghép cặp với W0, tích lưu trước chỉ làm chuẩn AP. Với ảnh nguồn, mỗi ảnh gốc có trọng số như nhau. Khi đồng điểm, mỗi phía thắng 1/2. Kiểm tra ảnh nguồn có nhãn trong 100 ảnh gốc mỗi lớp của benchmark, không thêm truy vấn hay xóa ảnh trùng. Báo riêng 17 lớp có cùng từ phổ biến nhất ở W0 và 8 lớp lệch. Nếu không tăng khả năng tìm nguồn, chỉ nói về mAP lớp.

Không tạo điểm kết hợp. Không thử thêm tiên nghiệm khác để cứu giả thuyết. Mọi kiểm tra ghép dùng bootstrap cụm lớp 5.000 lượt seed 42. Các CI là mô tả trên tập phát triển sau nhiều thử nghiệm.
