# P121 · Cùng một photo sai có gây mất AP ở nhiều lớp truy vấn?

Khóa 2026-12-25T04:13:07.9880073+07:00, chỉ phân tích sau chấm trên toàn Ext‑1. Dùng đúng worker của P120, bắt buộc khớp điểm chuẩn theo từng sketch. Không chỉnh encoder, không thêm tên lớp hoặc tài nguyên, không tác động lên điểm, không bỏ hoặc gộp ảnh trùng. Lần này chỉ dùng CLIP, FP, Qproj, P01 và Psham đã biết điểm. Không mở split khác.

Động cơ từ P120. Với cùng độ dịch góc, giữ vị trí giúp giảm một ít hỏng ở đầu nhưng không chứng minh hiệu ghép toàn bảng tốt hơn. Một khả năng khác là có những ảnh sai luôn được nhiều sketch khác lớp ưu tiên. Khi đó tập trung sửa đúng quan hệ giữa các patch của một ảnh có thể không giải thích phần lớn tổn thất.

Với ảnh sai p, định nghĩa L(q,p) bằng tổng 1/(R r) qua ảnh đúng đứng sau p, r là hạng KD của ảnh đúng. Tổng theo p bằng 1−AP của sketch. W(q,p) là chỉ báo p sai và vào top 200 KD. Lấy trung bình L và W theo lớp sketch c rồi tính tích vô hướng L_c W_d với c khác d. Xác suất nền là cùng phép đo sau khi tráo ID trong từng lớp photo, tính kỳ vọng chính xác bằng trung bình W_d theo lớp photo. Không dùng nhãn khi suy luận. Tất cả photo vẫn riêng lẻ.

Đại lượng chính là chênh thật trừ nền quy sang 100 lần đơn vị AP. Dự đoán lớn hơn 0 ở CLIP và giảm khi chuyển FP. Đối chứng chéo giữ W của CLIP khi thay L và giữ L khi thay W. Cần CI95 dương cả hai chiều giảm để quy cho giảm gánh nặng của cùng ảnh sai. Phân tách Qproj, P01, tráo vị trí so FP. Phải phân biệt giảm tuyệt đối với phần trăm tổn thất, không quy toàn bộ ΔAP cho đại lượng này. Bootstrap 25 lớp ghép, 10.000 lần seed 42, giữ c khác d theo ID thật kể cả sau lấy mẫu lại. Không lấy gallery statistics để sửa ảnh.

Tiền lệ truy hồi lân cận của Radovanović và cộng sự (JMLR 2010, https://jmlr.org/papers/v11/radovanovic10a.html) đo số lần vào danh sách lân cận. Ở đây kiểm tra chéo lớp có điều kiện trên từng lớp photo và quy trọng số theo tổn thất AP. Không nhận tính mới của đếm tần suất. Các truy vấn khác lớp có thể vẫn có ngữ nghĩa giống nhau.
