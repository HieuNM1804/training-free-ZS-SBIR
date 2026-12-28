# P88 · Lỗi CLIP còn trong Z có phụ thuộc vào hướng dịch đồng thời của hai ảnh?

24/12/2026. Chưa xem điểm P88. P83 cho cận 6.199 bộ ba có CLIP và Z gốc đúng nhưng hai hướng dịch sketch và trộn Z sai, có thể gồm hòa KD. P81 có ít nhất 1.423 cặp sketch và ảnh đúng từ 200 đầu Z xuống sau 1.000 đồng thời ở cả ba bảng, 26 sketch và 12 lớp. Chưa biết dịch photo có làm thay đổi bằng chứng riêng của cặp. Kiểm tra dưới đây chỉ phục vụ chẩn đoán Ext1, không mở TU.

## Khóa trước phép thử

Mỗi bên dùng ba RGB gốc và dịch ngang ±8 với phản xạ. Với h là embedding CLIP chuẩn hóa hoặc xác suất từ của Z nguyên bản, S = (q−·p− + q+·p+)/2, X = (q−·p+ + q+·p−)/2, I = (S+X)/2. Giữ tất cả view và chi phí, chỉ đảo ghép. S−X = (q+−q−)·(p+−p−)/2. I là tích hai trung bình. Thêm Z chỉ đổi sketch và chỉ đổi photo. Mỗi điểm độc lập từng ảnh.

Giả thuyết là hướng thay đổi của embedding khi dịch chứa thông tin ghép đúng bị bỏ qua, kể cả trước đầu đọc Z. Với mỗi ảnh đúng, dùng ảnh sai có điểm KD Z gần nhất cao hơn và thấp hơn riêng, bỏ mức gần nhất có nhiều ID bằng điểm, không chọn lại theo kết quả. Chia theo 1–200, 201–1.000 và sau 1.000 của Z và dấu CLIP ban đầu. Ở nhóm Z sai CLIP sai, dự đoán chênh biên đúng trừ sai của S so X dương ở cả hai đầu đọc. Đếm cùng bộ ba cả hai cùng sửa nghiêm ngặt dưới S trừ X, chia số cặp của nhóm, so với nhóm chỉ Z sai. Ở nhóm cả hai đúng không được tăng tỷ lệ phá cả hai. Tách hòa từng đầu đọc. Phân tích chính gộp ba dải, CI95 bootstrap ghép lớp 10.000 lần seed 42. Bác bỏ nếu CI dưới của một trong hai biên hoặc lợi thế sửa chung không dương, hoặc S phá nhiều hơn X ở nhóm cả hai đúng. Nếu S không vượt I thì chưa chứng minh lợi thế truy hồi, kể cả vượt Z. Chỉ sàng lọc tại +1,5 điểm trên Z tái lập.

P04 trên 500 sketch thăm dò có same 77,534 và cross 77,535 cho phép lật. Không tuyên bố toán tử mới. Ding et al., https://arxiv.org/abs/2305.16316 §3.2 chọn pha theo chuẩn, khác đổi ghép song phương. Raj et al., https://arxiv.org/abs/1612.01988 tích các trung bình trên quỹ đạo gợi đối chứng I. ±8 phản xạ không phải nhóm, không khẳng định bất biến. P88 không phân biệt biên ảnh và pha, chỉ kiểm tra tương tác ghép. Tìm theo polyphase anchoring và group invariant kernels Haar integration ngày 24/12. Dùng kế hoạch số và gallery cố định P86, nếu sai thứ tự khi hoán vị chỉ cho phép chẩn đoán khi không đổi thành viên 100/200, không có đảo vượt dung sai.

Nhánh research/photo-phase-exchange, nguồn từ 11d2661a và P86. python -B .review/test88.py qua 18 bảng giả, đối chiếu phép phản xạ và đại số. Gói và log ở .method-worktrees/photo-phase-exchange/docs/results/one-sketch. PID 134 P86 được xác nhận biến môi trường GPU 0, tiến trình 202 dùng GPU 0, GPU 1 trống 14.912 MiB.

Audit GPU 1 PID 271, SHA-256 63afcd926bc6c53742d62a3b625df51b5f3c2c1ca0ec039df29248b4f0ba4d21.
Giám sát PID local 50540 bằng .review/monitor88.py, kiểm tra .review/monitor88.log và .review/error88.log. Mỗi 45 giây lấy trạng thái qua transfer_slot. Chỉ chạy full Ext1 nếu vượt cổng chẩn đoán. Dữ liệu gốc ở /kaggle/working/sq_go88. Chưa tải bảng và chưa phân tích. Tài liệu arXiv về kernel cần xác minh lại mã bài trước khi trích dẫn.

Thu Dec 24 13:14:43 2026 Audit exit 1

Thu Dec 24 13:14:43 2026 {'numeric_and_fixed': True, 'exact_rank_metrics': False, 'passed': False}
464

Thu Dec 24 13:56:29 2026 Ext1 diagnostic exit 0
