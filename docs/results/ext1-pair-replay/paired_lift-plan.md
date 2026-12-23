# Kiểm định dấu qua từng phép biến đổi của đầu đọc R

Sketchy Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, Kaggle Tesla T4. Tiếp nối [ô trắng khớp vị trí](paired_depth.md). Không tạo thuật toán mới. Dùng lại đúng cặp và tập vị trí của lần trước. Đo thứ tự 24 lớp sai bằng [phép đo trước](paired_rivals.md), cân đều nguồn. Đối chiếu khi lệch tối đa 2,5 AP ở cả ba hệ. Tâm lớp photo chỉ dùng đo đầu đọc sau khi trích đặc trưng, không tính mAP từ các nhóm ô.

U là trung bình hướng value trước nhân attention. A là trung bình hướng của từng thông điệp đã nhân attention theo head. L là tổng thông điệp. So U, A và L với cùng tâm lớp photo F. T là tổng tích ngoài bậc một theo độ dài thông điệp, chuẩn hóa Frobenius, so với tâm photo cũng trích bằng T. R là căn có dấu trên T rồi chuẩn hóa, so với tâm R của photo. Kiểm tra khớp U với lần trước và bất biến T khi đổi dấu thông điệp. Đây là các phép đọc chẩn đoán tách riêng nhóm ô. Không đồng nhất với đóng góp từng ô vào AP.

Chỉ giữ giả thuyết đổi dấu do chuyển sang moment nếu trên ô trắng, L có cận trên âm và T có cận dưới dương, đồng thời R còn dương, cho tỷ trọng mất AP R ở cả tập đủ cặp và tập chặt. So U→A để xác định dấu đã đổi ở routing chưa. Đối chiếu tín hiệu cùng lớp bằng xác suất đoán đúng và đo hạng lớp sai cho B1, W0. Bootstrap 25 lớp truy vấn, seed 42, 5.000 lần. Không chọn biến thể theo điểm.
