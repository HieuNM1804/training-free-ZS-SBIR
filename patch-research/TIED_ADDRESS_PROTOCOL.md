# Mỗi ảnh và mỗi sketch một byte thì thông tin mất ở đâu?

[Một địa chỉ sketch](ONE_ADDRESS_RESULTS.md) vẫn cần một thứ hạng cho mỗi từ. Cắt photo còn từ mạnh nhất từng đạt 75,13 / 71,66 khi chấm bằng sketch đủ [ở đây](TWO_WORD_RESULTS.md). Kiểm tra giới hạn khi một ID photo phải phục vụ chung tất cả các ID sketch. Cùng 256 từ phổ biến sau gộp. Giữ quy tắc chọn ID sketch đã có. Photo nhận ID của từ có xác suất QG lớn nhất trong 256 mục. Với các photo trùng ID, dùng vector trung bình của chính nhóm đó. Đây là ước lượng hằng theo nhóm có sai số bình phương nhỏ nhất cho mọi cột, không có nhãn. Chấm một cặp ID bằng giá trị trung bình ở tọa độ từ sketch. Không dùng điểm phụ phá hòa.

## Phân rã

Giao hai cách mã hóa sketch (256 tọa độ hoặc một ID) và hai cách mã hóa photo (256 tọa độ hoặc một ID). Tách riêng lợi ích giữ nhóm bằng so với chỉ so ID bằng nhau, so với cosine giữa hai từ, hoặc với một ID photo và đọc trực tiếp điểm sketch tại ID đó. So với mốc FP và P376. Với nhóm photo cố định, dùng nhãn để chọn hậu kiểm một bảng có AP tốt nhất cho mỗi lớp. Đo thêm cách xếp nhóm theo tỷ lệ đúng thực của từng lớp. Hai phép này chỉ chẩn đoán, không đưa vào thuật toán. Đo số ID sử dụng, độ tinh khiết theo lớp đa số, AP và độ nhạy khi phá hòa theo hoán vị độc lập seed 42–46. Tách ảnh hưởng của việc gộp lên AP trung bình bằng cách lấy trung bình hai thứ tự gộp.

Mã một byte là chỉ mục 0 đến 255, không giả định hình học Hamming. Lưu cả chi phí bảng dùng chung. Đây là chẩn đoán và đối chứng cho hướng mới. So bằng mã có cùng độ dài ở hai đầu khi đánh giá đóng góp. A100 qua training-free.ipynb, cùng cách chuẩn bị và khoảng ghép theo lớp như trước. Không dùng TU-Berlin.
