# Sai lệch giữa hai miền có thật sự cùng hướng?

Đây là chẩn đoán sau khi đã xếp hạng. Không tạo mô tả mới, không ước lượng hướng để dịch chuyển, không chấm lại thứ tự sau khi dùng nhãn. [Liang và cộng sự](https://arxiv.org/abs/2203.02053) xét khoảng cách giữa hai bộ mã hóa văn bản và ảnh. Với SBIR chỉ có một bộ mã hóa ảnh. Cần đo lại trên đúng cặp nguồn. Cố định trước phép đo ở mọi trạng thái đã lưu của hai đầu đọc, chỉ quy phần biên xếp hạng cho đầu ra fixed-prefix chuẩn.

Với sketch q và photo nguồn y đã chuẩn hóa đặt d = q − y. Gọi s, c, m lần lượt là trung bình của d trong cùng nguồn, cùng lớp và toàn bộ truy vấn. Do các nhóm lồng nhau, trung bình bình phương độ dài d bằng tổng của bốn lượng.

1. Trung bình bình phương độ dài d − s, biến động giữa bản vẽ cùng nguồn.
2. Trung bình bình phương độ dài s − c, sai lệch riêng theo nguồn trong lớp.
3. Trung bình bình phương độ dài c − m, sai lệch riêng theo lớp.
4. Bình phương độ dài m, dịch chuyển chung.

Trọng số đều cho 14.179 truy vấn. Dùng đủ cả nguồn chỉ có một bản vẽ. Thành phần đầu bằng 0 ở nguồn này theo định nghĩa thực nghiệm. Các trung bình theo nhóm đều có nhiễu lấy mẫu. Kiểm tra phụ bằng tích vô hướng giữa các trung bình của hai lớp khác nhau để tránh đánh giá quá cao hiệu ứng chung. Không giả định mọi thành phần riêng theo nguồn đều là nhiễu.

Cùng cách tách, phân bổ từng biên cosine vào y, d − s, s − c, c − m và m theo tính tuyến tính. Cặp sai được tính theo mức mất AP trên xếp hạng gốc. Dấu dương ở biên xếp ngược nghĩa là tăng chênh lệch sai trừ đúng, không phải số điểm AP có thể khôi phục. Chỉ báo cáo tích vô hướng và tổng theo lớp. Không lưu vector hướng trung bình vào tệp kết quả. Bootstrap 5.000 lần theo 25 lớp, seed 42, tính lại thành phần chung ở từng lượt. Mọi ước lượng chỉ mô tả Ext‑1.
