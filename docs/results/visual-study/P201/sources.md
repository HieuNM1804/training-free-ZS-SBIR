# P201 · Hai phép thay đổi đồng thời trong P200

Cùng CLIP ViT-B/32, cùng một bộ 32.875 token CLIP. Nguồn trực tiếp của đối chứng là mã `experiments/side_fp49` với tệp `paired.tgz` SHA-256 f5f4d9354671066c1337485a665c7e7aa5881f0dddc10b1d5f0fcc0fc0c1320b và mã của P200 ở `bb2b2d8e`. Mỗi phía có mẫu cố định. Bộ ID giữ nguyên thứ tự, SHA-256 với int32 little-endian là 22e4f24767b88e589f5a73ec4f0cc20f77cb342944b4ac068d171bd99ac6111c.

Với p=softmax(100z), căn p là vector đơn vị cùng hướng với exp(50z). p chuẩn hóa L2 cùng hướng với exp(100z). Cả hai là các biểu diễn quen thuộc. Nếu giữ cố định sketch thì tích vô hướng của hai phân bố tỉ lệ với cos(Unit_q,Unit_i) nhân độ dài L2 của p_i. Độ dài lớn khi khối lượng tập trung vào ít từ. Đây là đồng nhất thức số thực. AP còn phụ thuộc làm tròn và thứ tự hòa. Thay cách biểu diễn, kể cả xấp xỉ hệ số nhiệt độ, không được xem là đóng góp mới. P201 chỉ chẩn đoán.

Đối chiếu nội bộ qua archive.py sau chấm. Không truyền điểm hay nhãn từ bản cũ cho evaluator. Do khác lần chạy, không thể chứng minh mọi khác biệt với tích vô hướng chỉ do mẫu số. Xem plan.md cho các điều kiện bác bỏ.
