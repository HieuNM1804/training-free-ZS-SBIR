# Biết ảnh nguồn giúp được bao nhiêu cho mAP?

18/12/2026 · Ext‑1 phát triển · research/source-ap-bound tại e04f01ef40504c31c564b8cfdf6853175ac83488 · T4. [Hai tên](distinct_pair.md) cải thiện ghép nguồn nhưng giảm mAP. Kiểm tra độ nhạy nội tại của AP theo lớp, dùng nhãn chỉ sau khi thứ hạng của [z](refine_measure.md) đã cố định. Đây là giới hạn cho chẩn đoán. Không có thay đổi nào ở đặc trưng, thuật toán hay evaluator.

Cố định thứ tự tương đối của 17.099 ảnh khác. Đo chênh AP nếu một mình ảnh nguồn lên vị trí đầu, nếu chọn đều một ảnh đúng, nếu cho phép chọn ảnh đúng mang lại mức tăng lớn nhất, và đối xứng nếu một ảnh sai về vị trí cuối. Đối chiếu trực tiếp từng truy vấn với cách tính trên chuỗi nhị phân. Chứng minh thêm giới hạn độc lập với thứ hạng bằng số lượng ảnh đúng của từng lớp. Mỗi thao tác chỉ thay vị trí, giữ mọi bản sao trong gallery.

Để biết bậc lớn của thay đổi cần có, tìm bằng chia đôi số vị trí ít nhất trên mỗi truy vấn cho phép đạt +1,5 điểm mAP theo trung bình tập nếu luôn chọn đúng vị trí có lợi nhất. Xét riêng đưa t ảnh đúng cuối lên đầu và đưa t ảnh sai đầu xuống cuối, giữ thứ tự các ảnh khác. Không áp dụng khi suy luận. Bootstrap 25 lớp với trọng số truy vấn, 5.000 mẫu seed 42, giữ gallery cố định. Không dùng trần này để loại cơ chế có khả năng thay đổi thứ tự của nhiều ảnh khác.
