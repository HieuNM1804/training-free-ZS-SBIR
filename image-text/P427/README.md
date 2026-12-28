# P427 · Thứ hạng DD có phân biệt được hai từ hữu ích?

Chẩn đoán có nhãn trên cùng nhóm khó và các cặp P426. Trong 32 từ DD, dùng nhãn ở một nửa gallery để lập cặp có AP cao nhất rồi chấm trên nửa còn lại và đổi vai. Trong mỗi cặp, chọn từ được DD xếp cao hơn. Mỗi sketch được tính một lần sau khi lấy trung bình hai chiều. Chênh lệch dùng bootstrap ghép theo lớp 10.000 lần, seed 42.

|Đại lượng trong nhóm khó|Ext-1, 3.253 sketch|Ext-2, 3.910 sketch|
|---|---:|---:|
|AP chọn theo DD|48,298|63,023|
|AP hai từ bằng trọng số|52,784|66,868|
|Kỳ vọng AP rút đều một từ|49,119|63,597|
|Chọn DD trừ giữ đều cặp, CI 95%|−4,486 [−5,065, −3,978]|−3,845 [−4,670, −3,166]|
|Chọn DD trừ rút đều, CI 95%|−0,821 [−1,314, −0,389]|−0,574 [−0,951, −0,291]|
|Chọn đúng khi AP khác nhau|48,02%|48,01%|
|Tỷ lệ đúng có trọng số chênh AP|43,05%|45,65%|
|Tỷ lệ có trọng số cần để hòa với cặp|81,05%|74,75%|

Bác bỏ chọn một từ theo DD trong đối chứng này. Chênh lệch theo cặp có ảnh hưởng tới AP, nên độ chính xác đếm đơn thuần chưa đủ. Điều kiện hòa là tổng AP cặp trừ tổng AP thấp hơn, chia tổng khoảng cách AP giữa hai từ. Đã kiểm đẳng thức với sai số dưới 1e-9. Việc lập cặp đã điều kiện hóa trên nhãn và thứ hạng DD. Không suy ra đảo thứ hạng trên tập tự nhiên có lợi, không tính thành mAP toàn tập hay phương pháp suy luận. Tái lập bằng `python -B ket-qua/anh-anh/P427/report.py` sau P301 và P426. Xem [choice.csv](choice.csv).
