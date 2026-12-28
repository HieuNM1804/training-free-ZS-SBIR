# P456 · Contrôle bổ sung theo đúng từ và hạng

Xét cùng một ID từ ngoài danh sách DD có cùng hạng tốt nhất qua 22 đối chứng P350. Từ này xuất hiện từ hai lần ở sketch i, chỉ một lần ở j. Hai sketch khác lớp và từ đó không phải tên thật của bên nào. Cả hai đều thuộc nhóm trượt 32 ở bốn cách đọc P376. So sánh AP của chính từ này cho lớp i trừ lớp j, trung bình hai nửa P302. Ghép có hướng, mỗi cặp sketch và từ hợp lệ một phiếu. Để kiểm tra khác biệt độ khó của lớp, trừ thêm AP trung bình của toàn từ điển theo từng lớp, chỉ ở hậu kiểm. Báo cả mẫu đầy đủ và nhóm sâu. Không dùng dữ liệu liên ảnh để dự đoán.

Khoảng 95% theo bootstrap lớp hai đầu, dùng cùng trọng số lớp khi làm i và j, 10.000 lần seed 42. Báo kiểm tra bỏ từng lớp. Kiểm tra độ nhạy khi mỗi từ một phiếu. Chỉ chấp nhận liên hệ ổn định nếu cả chênh ban đầu và hiệu chỉnh đạt ≥1,5, hai cận dưới dương trên cả hai split, cùng dấu khi mỗi từ một phiếu. Không suy ra nhân quả hoặc mAP benchmark.
