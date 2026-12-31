# Kiểm tra độ ổn định của hướng patch theo nét

Chốt trước khi chấm. Hai split Sketchy đã dùng để phát triển, giữ TU-Berlin riêng. ViT-B/32 đóng băng. Mỗi sketch xử lý độc lập với ba bản dịch chữ nhật nền trắng như viewbank.py. Ảnh dịch lên 16, trái 16 và xuống phải mỗi trục 16 pixel. Photo FP cố định. Chấm toàn gallery bằng AP toàn bộ và AP@200, thêm P@100 và P@200. Không điều chỉnh tham số theo AP.

Xét 12 patch có cosine cao nhất với FP gốc. Trừ hình chiếu lên FP riêng từng bản rồi chuẩn hóa L2. Với mỗi ô gốc, tính trung bình cosine của hướng dư với các ô đích, trọng số bằng số pixel mực chung có tính độ đậm. Mỗi bản có trọng số ngang nhau. Yêu cầu độ phủ mực trung bình ô gốc ít nhất 0,001 và còn mực sau cả ba phép dịch. Không gọi ô không đo được là patch xấu.

Đối chứng sai lấy ô khác trong 49 ô cùng sketch có ảnh hưởng lên các ô đích rời nhau ở cả ba bản, chênh bán kính không quá nửa ô và tỉ lệ mực từ 1/2 đến 2. Chọn theo khoảng cách log2 lượng mực tuyệt đối nhỏ nhất, hòa lấy chỉ mục nhỏ hơn. Giữ nguyên hướng gốc, thay ba vùng đích. So cặp trên đúng cùng ứng viên đủ điều kiện. Báo số ô và sketch còn lại.

Tiêu chí chính là AUC trong từng sketch để phân biệt AP patch gốc cao hơn FP với bằng hoặc thấp hơn FP. Chỉ tính khi có cả hai loại, hòa tính 1/2. Mỗi sketch một phiếu. So AUC ghép đúng với ghép sai và với cosine ban đầu. Bootstrap theo lớp ghép cặp 10.000 vòng, seed 42, trọng số theo số truy vấn. Chỉ sang bước chọn patch nếu hơn cả hai trên cả hai split, cận dưới 95% của cả bốn chênh lệch dương. Báo riêng chênh cosine đúng trừ sai và AUC trên mọi ứng viên có mực kể cả thiếu đối chứng. Nếu không qua, dừng, không tối ưu selector hay ghép hệ số. FP gốc và FP trung bình 4 bản là mốc cùng chi phí mã hóa. Tất cả phép dùng AP để so sánh là hậu kiểm.
