# P524 · AUC phân biệt sketch có dự báo mức tăng AP trên photo?

Loại giả thuyết. So trực tiếp thứ hạng của tích vô hướng trước phép đổi thang KD trên tất cả 14.179 và 12.694 sketch. DD đạt 76,251 / 74,527. Thay xác suất bằng log xác suất trừ trung bình đạt 68,852 / 73,940. Biết AP của cả hai để chọn riêng từng sketch chỉ đạt 77,282 / 78,823. Đây là chẩn đoán, dùng nhãn sau khi có điểm. Trần này chỉ áp dụng cho hai cách đọc đã thử.

Trên neo P523, tương quan thay đổi AUC với thay đổi AP là 0,176 / 0,133. Sau khi trừ trung bình theo ảnh nguồn, r còn 0,081 [0,032, 0,134] và 0,121 [0,071, 0,176], dưới 0,2. Thay đổi hình học yếu trong dự báo truy hồi. CI bootstrap cụm lớp 10.000 lượt seed 42.

Kiểm tra phụ dùng KD trên GPU có sai lệch tuyệt đối trung bình 0,00555 / 0,00384 và tối đa 0,109 / 0,693 điểm AP so P376. Giữ P376 làm mốc chính thức. Xem scores.csv, corr.csv, checks.json. Chạy run.py launch, run.py check, report.py với cache P308, P350, P351 và kết quả P289, P376, P523.