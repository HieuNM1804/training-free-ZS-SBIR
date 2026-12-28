# P461 · Đưa tên đối thủ truy hồi trở lại phép chọn hai tên

Giữ nguyên neo P449 và các cặp P460. Chỉ xét cặp có tên c của lớp photo sai chung thuộc từ điển. Còn 673 / 769 neo, 22 / 18 lớp. Đã biết số lượng trước khi lập kế hoạch. Nhãn chỉ trong chẩn đoán sau chấm. Không có truy hồi dùng nhãn, không dùng TU.

Đặt L(i,a) bằng log xác suất P308. Chọn gán hai tên khác nhau cho hai sketch để cực đại tổng L. Kiểm tra tỷ lệ cặp (a,b) đúng khi cho phép thêm tên c của lớp photo sai, so với thêm tên d chọn đều trong tất cả tên lớp có sẵn trừ a,b,c. Tính kỳ vọng chính xác, không lấy mẫu. Chính là chênh tỷ lệ đúng khi thêm d trừ khi thêm c. Hòa nhận phần bằng nhau giữa mọi gán tốt nhất. Kiểm tra chéo qua tích xác suất và đối chiếu hai tên với P449. Một phiếu cho mỗi neo, trung bình đối thủ. Kiểm tra phụ dùng d theo tần suất lớp photo sai ở các neo đủ điều kiện trừ a,b,c, và trường hợp chỉ một sketch chọn giữa ba tên. Kiểm tra thêm khi bỏ pilot. Báo cả xác suất tên c vượt a trên bản vẽ của a.

Chỉ giữ giả thuyết loại đối thủ thực đã thổi phồng kết quả nếu chênh ít nhất 10 điểm phần trăm và cận dưới dương ở cả hai split, giữ dấu theo tần suất và khi bỏ pilot. CI ghép cụm lớp neo, cố định các đối thủ, 10.000 lượt seed 42. Có thiên lệch do chọn sẵn ca retrieval sai. Nếu xác nhận, cần kiểm tra lại với các cặp không chọn theo lỗi trước khi khái quát.
