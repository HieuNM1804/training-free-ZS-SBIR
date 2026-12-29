# P857 · Thuộc tính của ốc sên

P856 thất bại với hình vỏ xoắn. Đối chứng song song nghĩa hành động và cơ thể, không chỉnh tham số. Giữ ba câu gốc có spiral shell, square frame, curved beak trong danh sách đối chứng. Lặp cùng 25 cấu hình, cùng tách nguồn theo P856, mọi sketch của cả hai tập, giữ cả câu thay tên không có trong lớp đích để đo cạnh tranh. Trước khi đo, dự đoán mô tả hành động chậm sẽ cải thiện so với vỏ xoắn. Đo thêm hình đối chứng thân thể. Đo cho cửa sổ và vẹt bằng cùng loại thuộc tính. Không chọn câu theo kết quả, không nhận là zero-shot. Bootstrap theo nguồn và lớp như P856. Giữ nguyên encoder, ảnh và gallery.
2026-12-29T12:41:34.7381679+07:00
## P858 · Độ nhạy của điểm theo phân bố xác suất

Trước khi phân nhóm, chia theo dấu thay đổi xác suất và top 1 giữ nguyên. Tính tổng chênh AP từng nhóm chia cho toàn bộ truy vấn của lớp, kiểm tra bảo toàn chênh AP. Báo mọi lớp bị tác động ngoài đích và xác suất trước, sau. Hậu kiểm, 10000 bootstrap nguồn, seed 42.
## P859 · Khả năng phân biệt và dịch xác suất

Hậu kiểm trường hợp window, glass panes so với mặc định. Cố định cặp window và door do P858 phát hiện. Chỉ dùng thứ tự xác suất window giữa hai nhóm để đo AUC, so với thay đổi tỷ lệ top 1 và log odds theo từng nhóm. Đối chứng dùng mọi lớp còn lại. Nếu AUC giảm hoặc CI chứa 0 sẽ không coi gain AP của window là bằng chứng tăng tách lớp. Ghép bootstrap nguồn trong từng lớp, 10000 lượt seed 42, giữ cặp trước và sau trên cùng mẫu. Trọng số theo số truy vấn. Không đưa nhãn vào điểm.
2026-12-29T12:58:13.8829850+07:00
