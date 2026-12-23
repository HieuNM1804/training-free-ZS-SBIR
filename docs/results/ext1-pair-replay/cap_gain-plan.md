# Giới hạn đáp ứng chung theo phương sai của các head độc lập

17/12/2026, `research/shared-token-gain`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Tesla T4, Ext‑1 phát triển. [Giả thuyết, nguồn và toán tử](coherent-plan.md) · [GPU](../../../experiments/ext1_pair_replay/coherent.py) · [Dữ liệu](coherent.npz) · [Bootstrap](coherent.txt) · [Mã kiểm tra](../../../experiments/ext1_pair_replay/coherent_report.py).

Độ khuếch đại bình quân theo năng lượng trên S và phần phân lớp là 2,08656 và 1,83107. Chênh +0,25549 [0,22441, 0,28637]. Với đọc đều là 2,10068 và 1,87418, chênh +0,22649 [0,19145, 0,26086]. Cả hai dương trên 25/25 lớp. Đối chứng dấu có kỳ vọng (12−L)/11 vì mỗi cặp head khác nhau có tích dấu trung bình −1/11. Đây là đẳng thức khi giữ hệ tọa độ, không phải bằng chứng độc lập. Tín hiệu trong lớp đạt 1,765 và 1,815. Đây là vị trí của tín hiệu trong phổ, chưa đo thiên lệch xếp hạng.

## Khóa trước khi đo retrieval

Chọn h gần 1 nhất theo từng tọa độ với h²λ ≤ 1 để đáp ứng chung không có phương sai lớn hơn mức các head độc lập. Nghiệm h = 1/√max(1,λ). Thay vector sketch q bằng normalize(q W diag(h) W⁻¹), giữ nguyên photo F. Một cosine, không dùng nhãn, ảnh khác, từ hay gradient, không đổi backbone. Giả định cần kiểm tra là mức khuếch đại khi dịch toàn bộ patch phản ánh thiên lệch gây lỗi thực. Hai hiệp phương sai chỉ lấy từ trọng số, không khớp với dữ liệu.

Giữ nếu mAP@all ≥ 71,39 và cận dưới 95% dương so với F zero-data 69,159 và mốc lịch sử 69,389, 5.000 bootstrap lớp ghép cặp seed 42. So thêm Gram. Cần giảm tỷ lệ năng lượng tâm sketch so với giữa lớp trong metric điểm photo gốc để ủng hộ cơ chế, giữ nguyên chuẩn từng ảnh sau đổi. Chẩn đoán này tách khỏi chấm điểm. Trượt thì dừng, không chỉnh ngưỡng hoặc thêm nhánh.
