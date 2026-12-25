# P152 · Hướng can thiệp có phụ thuộc từng sketch?

**Đổi dấu ở nhiều sketch, phần trùng thêm nhỏ.** Khi thay riêng phía sketch hoặc photo, AR ưu tiên phía sketch và QQ ưu tiên phía photo trên cùng 9.535/14.179 truy vấn. So với ghép tùy ý giữa các sketch cùng ảnh nguồn, phần vượt chỉ 0,416 điểm phần trăm. Chưa đủ để đề xuất cách chọn phía theo sketch. Cần kiểm tra riêng thành phần thứ tự, phân bố trọng số và value ở P151.

Phân tích hậu nghiệm từ [P148](../P148/README.md) trên Ext‑1. Tính x=1[AP(ARq)>AP(ARp)], y=1[AP(QQq)<AP(QQp)]. Kỳ vọng khi xếp ngẫu nhiên y trong từng nhóm g giữ nguyên số lần ưu tiên là Σ n_g x̄_g ȳ_g/N. Hạng sau 1.000 được xác định theo CLIP ban đầu và giữ cùng ID ảnh đúng khi tính đóng góp AP. CI95 ghép 25 lớp, 10.000 lượt seed 42. Các giá trị đều theo phần trăm hoặc điểm phần trăm.

|Phạm vi|Trùng|Kỳ vọng cùng lớp|Vượt [CI95]|Kỳ vọng cùng nguồn|Vượt [CI95]|
|---|---|---|---|---|---|
|Toàn bảng|67.247|66.485|0.762 [0.292, 1.347]|66.832|0.415 [0.146, 0.755]|
|Sau 1.000|70.393|69.743|0.650 [0.263, 1.143]|70.022|0.371 [0.132, 0.672]|
|Cùng trọng số mỗi nguồn|68.392|67.658|0.733 [0.280, 1.288]|68.007|0.385 [0.137, 0.697]|
|Sau 1.000, đều theo nguồn|71.512|70.872|0.640 [0.254, 1.134]|71.150|0.362 [0.118, 0.665]|

Trong toàn bộ cặp đúng–sai mỗi truy vấn, lấy chênh lệch khi đổi sketch trừ đổi photo. AR sửa thêm 2,337 điểm và làm hỏng ít hơn 3,571 điểm so với thứ tự CLIP. QQ sửa ít hơn 6,606 điểm, còn số hỏng tăng 3,576 với CI95 chứa 0. Đây là thứ tự KD, gồm hòa đã phân hạng, không quy số cặp sang AP. Ghép trong nhóm không loại trừ độ khó riêng của sketch. Thừa hưởng giới hạn P148 khi có hòa. [Thiết kế](plan.md) · [Chi tiết](decision.json). Chạy check.py từ thư mục có ket-qua, chỉ đọc bản ghi evaluator P148, không chạy lại truy hồi.
