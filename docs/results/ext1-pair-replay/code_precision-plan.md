# Kiểm tra số học của ánh xạ từ text về CLS

18/12/2026 · Ext‑1 phát triển · research/semantic-code-identifiability tại e04f01ef · T4. Lượt kiểm tra nghịch đảo trước cho sai số lớn nhất hơn 0,001 trên FP32 và trị kỳ dị nhỏ. Không thay ngưỡng, không thay bất kỳ điểm truy hồi nào. Phân biệt lỗi tính phép chiếu, lỗi lượng tử hóa posterior và lỗi không xác định duy nhất.

Từ cùng x và T gốc đã lưu ở float32, so trong double ba bản. A là descriptor FP32 đã dùng khi chấm. B tính tích ảnh–text và softmax trong float64 rồi chỉ đưa z về float32 trước log. C giữ float64 toàn bộ. Tất cả giải bằng cùng toán tử tuyến tính trong double, dùng đủ 33.121 tên. Tính tỷ lệ bình phương sai số dọc vector kỳ dị phải nhỏ nhất, xác nhận trực tiếp chuẩn của CT trên vector đó và góc giữa hai vector tương ứng ở hai miền. Không thêm bước giải mã vào thuật toán. Chỉ nói phép tính FP32 trước khi lưu z chi phối sai số khi trung bình bình phương sai số của B dưới 1% của A ở cả hai miền. Không chạy thêm xếp hạng.
