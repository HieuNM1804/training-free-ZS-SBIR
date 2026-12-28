# P293 · Tên đúng hay từ bị thay thế?

Chẩn đoán có nhãn ở evaluator trên cả hai tập phát triển, seed 42. Không phải phương pháp hợp lệ. Chỉ sửa trọng số trong sketch. Ở mỗi ca sai top 1 có tên trong từ điển, chọn đều hạng 1–5 như P288. Gọi a là hiệu trọng số từ được chọn r và tên chuẩn y. Thử đổi riêng q_y thành q_y+a, riêng q_r thành q_r−a, rồi đổi cả hai. Nếu tên đúng ở hạng 2–5, a có thể âm. Các đối chứng một chiều dùng trọng số chưa chuẩn hóa để cô lập từng số hạng của tích vô hướng. Hạng KD được chấm bằng evaluator gốc. Không loại bản trùng.

|Thay đổi|Ext‑1|Ext‑2|
|---|---:|---:|
|DD|76,251|74,527|
|Chỉ tên chuẩn|88,334|90,730|
|Chỉ từ được chọn|76,307|74,586|
|Hoán vị cả hai|88,482|90,937|

Đã kiểm tra AP hoán vị của từng sketch với P288 seed 42. Bootstrap cụm lớp 10.000 lần cho chênh lệch hai đối chứng một chiều +12,03 [8,63, 15,82] và +16,14 [10,34, 22,39]. Tính trung bình theo hai thứ tự thay đổi, riêng số hạng của tên chuẩn đóng góp 12,129 trong 12,231 và 16,277 trong 16,411 điểm tăng. Chỉ kết luận cho phép hoán vị này. Đối chứng không loại trừ các cách nhận ra từ gây nhiễu khác. Không cho thấy mô hình tự dự đoán được tên đúng. `components.csv` báo cả nhóm ngoài 512.
