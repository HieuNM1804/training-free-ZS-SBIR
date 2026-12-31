# P1121 | Theo dõi cùng đối thủ qua từng block

Ở 69/150 và 72/143 lỗi tên N49, lớp nhầm đã thắng ở cả hai nửa mẫu khi đọc CLS sau block 11. Chưa xác định phía gây lỗi.

Dùng điểm đã lưu từ P1095, P1111, P1119 và P1120. Đo tỷ lệ ảnh lớp nhầm xếp trên ảnh đúng trong từng cặp, hòa tính nửa. Cố định lớp nhầm theo tên N49 cuối trong tập tên đã ánh xạ. Dùng cosine sau trừ trung bình kênh ở các trạng thái trung gian. Không dùng nhãn hoặc nguồn khi suy luận.

Trong flips.csv, ở CLS11 có 53 / 36 ca nghiêng về lớp đúng cả hai nửa, 28 / 35 ca chưa rõ. Sau attention block 12, 8 / 10 ca chuyển từ đúng sang sai rõ ràng, 4 / 2 theo chiều ngược. Đây là phép đo hình học qua hai phía, không đo xác suất từ.

Trong summary.csv trên 110 / 98 bộ ba P1120, chênh lệch lỗi giữa đối thủ và lớp đối chứng tăng 10,21 / 15,40 điểm phần trăm sau attention cuối. Cận dưới đồng thời Ext‑1 chỉ 0,005. Lớp đối chứng giảm nhiều hơn ở Ext‑1, đối thủ tăng nhiều hơn ở Ext‑2.

Trong control.csv ghép 100 / 108 sketch gọi sai với các sketch gọi đúng chung lớp, chung đối thủ và chung nửa mẫu. Dùng ảnh nửa kia để đo. Chênh lệch lỗi tăng 21,60 / 16,48 điểm. Trừ tiếp xu hướng chung ở các lớp khác còn 14,83 [7,29, 22,37] / 5,40 [−5,84, 16,64]. Bootstrap 10.000 lượt theo lớp seed 42. Khoảng đồng thời theo từng nhóm phép đo. Nhóm được chọn theo đầu ra cuối nên không xác lập nguyên nhân. Chưa có mAP mới.

Chạy audit.py, control.py, flips.py, verify.py. Kế hoạch ban đầu và hai hậu kiểm có ghi thời điểm riêng.
