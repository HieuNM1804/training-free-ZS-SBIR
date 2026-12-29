# P861 · Kiểm tra P860 trong từ điển của P376

Giữ các câu và cặp đã chọn từ P857, dùng riêng 32.875 token. Đổi duy nhất một câu ở sketch. Không thay bảng photo. Chẩn đoán hậu kiểm có nhãn, không tính là phương pháp. Áp dụng đúng phép phân rã P860, giả thuyết phần chung cùng dấu và chiếm hơn nửa giá trị tuyệt đối ở cả hai lớp. Báo cả khi không chuyển được qua từ điển. Kiểm tra AP gốc P376, sai số tái lập và CI theo nguồn 10.000 lượt seed 42. Hai giao thức 601 và 32.875 còn khác nhau ở mẫu câu photo.
2026-12-29T14:20:58.8675127+07:00
## P862 · Tái lập cách nhân P376
P861 vi phạm ngưỡng lệch tối đa 0,01 điểm với P376 trên Ext-2. Mã hóa lại photo theo P308, từng lô 8 giữ nguyên thứ tự và hash ảnh, chấm bốn hàng như factor.py. Giữ nguyên ngưỡng, phép thay từ và các nguồn. Chỉ so với baseline cùng lượt nếu qua kiểm tra. Không đưa vào mốc hệ thống.
2026-12-29T14:25:33.7916250+07:00
