# P549 · Tên lớp ngoài 32 từ đầu

Trên 136 / 145 sketch có tên thật ở hạng 33–512, bỏ tên đúng khỏi đầu ra làm chênh attention so với một từ đổi từ +5,262 / +7,995 thành −6,670 / −0,184 điểm AP. Giữ cố định đề xuất chọn ở nửa gallery đối diện, so với bỏ từ sát hạng. Hiệu ứng ở attention trừ hiệu ứng ở DD là +0,783 [−1,923, 3,442] / +0,659 [−2,898, 4,601]. Chưa đủ bằng chứng attention phụ thuộc vào tên nhiều hơn DD. Khớp từng ID từ và từng điểm gốc P540. Xem sensitivity.csv.

Chỉ chẩn đoán có nhãn. Ghép lớp theo sketch, bootstrap 10.000 lần seed 42. Tái lập bằng report.py sau P547. P549 cần chạy thêm run.py launch và run.py check với cache P525.