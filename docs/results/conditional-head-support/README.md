# Các patch có cùng dựa vào một head attention không?

Phép đo kiểm tra xem hệ số A(w) của [phương pháp gộp bằng chứng](../local-lexical-agreement/README.md) có thể thay bằng tín hiệu phân bố giữa các head hay không. [Rawlekar và cộng sự, mục 3 và hình 6](https://arxiv.org/html/2603.26127v1) phát hiện thông tin định vị vật thể phân bố trên nhiều thành phần attention trong ViT tự giám sát. Thí nghiệm của họ chọn nhóm head bằng tương quan bản đồ Q, K và V. Trên CLIP, ở đây kiểm tra một cơ chế hẹp hơn bằng một phép biến đổi xác suất cố định.

Gọi T(h|i) là tỷ trọng attention từ CLS đến patch i của head h trong tổng attention của 12 head đến cùng patch. Áp dụng T lên cả phân bố vị trí a và phân bố có điều kiện theo từ b = P(i|w). Theo Cauchy–Schwarz, hệ số Bhattacharyya B(Ta,Tb) luôn lớn hơn hoặc bằng B(a,b). Vì thế có thể tách chi phí −log B(a,b) thành chi phí sau chuyển sang head và phần còn lại. Phần còn lại có thể gồm mất mát do chính phép gộp nhiều vị trí vào 12 tọa độ. Đối chứng chuyển vị trí theo nửa chu kỳ trên khối lượng tích lũy của a giữ nguyên phân bố biên của head. Sai số kiểm tra lớn nhất 2,39 × 10⁻⁷.

| Cấu hình trên toàn bộ hai split | Ext-1 | Ext-2 |
|---|---:|---:|
| Chưa thêm hệ số hỗ trợ A | 76,104 | 75,256 |
| Dùng toàn bộ A | 76,348 | 75,121 |
| Chỉ dùng B(Ta,Tb) | 76,108 | 75,261 |
| Tráo vị trí, giữ phân bố biên | 76,105 | 75,256 |
| Chỉ dùng phần còn lại A / B(Ta,Tb) | 76,347 | 75,123 |

Khi lấy trung bình chi phí theo phân bố từ ban đầu, phần giữ lại qua T chiếm 3,50% / 3,77% tổng chi phí, so với 0,81% / 0,83% khi tráo vị trí. Tín hiệu giữ lại làm đổi từ đứng đầu ở 67 / 53 sketch. Chênh mAP với đối chứng tráo vị trí là +0,003 [−0,004, +0,009] và +0,005 [−0,013, +0,023]. Chưa có bằng chứng rằng chỉ cần độ phân tán giữa các head để giải thích tác động của A. Không thể kết luận mọi head đều kém quan trọng.

Hai T4, 14.179 / 12.694 sketch và đủ 17.100 / 12.552 photo kể cả bản trùng. Cố định toàn bộ đường đọc từ và hình học khi thay A. Không chuyển sang TU. [Phép biến đổi](../../../tf_sbir/conditional_head_support.py) · [Mã chấm](../../../experiments/conditional_head_support/study.py) · [Ext-1](results/channel-sketchy_1.json) · [Ext-2](results/channel-sketchy_2.json)
