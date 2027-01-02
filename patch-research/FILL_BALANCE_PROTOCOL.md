# Vì sao mức tăng ròng của tô xám nhỏ trên FP và P376?

Hậu kiểm câu hỏi của người dùng trên [sáu hàng đã công bố](FP_FILL_AUDIT_RESULTS.md). Không đề xuất phép tô mới. Giữ nguyên mực và tất cả ảnh RGB, dùng đúng cache đã kiểm tra từ pixel và phép tráo giữ các mức xám trong phần có thể tô của từng ô. Từ số liệu lớp đã xem, cá đuối và cốc đổi dấu trên FP. Cần phân biệt hiệu ứng nhỏ trên từng truy vấn với việc cứu một số truy vấn rồi làm hỏng số khác.

Với từng sketch và cùng gallery, lấy d = AP(giữ khoảng rỗng) − AP(gốc) trên thang 100. Lấy trung bình phần d dương G và phần −d dương L, đều chia cho toàn bộ số sketch. Kiểm tra G − L bằng chênh mAP. Trần chọn theo AP thật là mAP gốc + G, chỉ để chẩn đoán. Đo số sketch tăng, giảm ít nhất 5 điểm AP, trung vị |d|, số truy vấn hết trắng và mới trắng trong top 200. Tách phần triệt tiêu bên trong từng lớp và giữa các lớp bằng cách so E|d| với E|E[d|lớp]| rồi |E d|. Giữ trọng số theo số sketch. Nếu L dưới một nửa G thì không mô tả là mất đa số lợi ích.

Lặp cả với tráo so gốc và giữ khoảng rỗng so tráo. Phần tăng cùng có ở hai thứ hạng đo bằng trung bình min(max(d,0), max(d_tráo,0)). Tính tương tự cho phần giảm. Đây là phần trùng số học trên từng truy vấn. Một thứ hạng tráo seed 42 không xác định nguyên nhân. Không dùng số liệu để chọn sketch khi truy hồi.

Tính lại đầy đủ KD-SBIR cho 6 hàng, 2 split, kiểm tra khớp bảng gốc, 10.000 bootstrap cụm lớp seed 42. Không mở TU-Berlin. Nếu không có lợi thế nhất quán khi giữ vị trí so tráo, tiếp tục đóng nhánh này bất kể trần hậu kiểm. Cân nhắc lại các hướng khác trước thí nghiệm mới.
