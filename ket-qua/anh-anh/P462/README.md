# P462 · Tên đối thủ khó ngay cả khi không chọn trước các ca sai

Chọn lớp của photo sai có tích vô hướng lớn nhất cho mọi sketch. Chỉ dùng nhãn để chẩn đoán sau khi chấm. Trên 14.179 / 12.694 sketch, 12.057 / 9.734 đủ tên và cặp. So với thêm tên ngẫu nhiên, thêm tên lớp đối thủ làm tỷ lệ ghép đúng giảm 19,26 [15,06, 24,12] / 23,04 [18,89, 27,00] điểm phần trăm. Cả hai truy vấn đúng top 1 vẫn có chênh 5,17 / 7,68. Bỏ toàn bộ tọa độ tên lớp khi xác định đối thủ giữ chênh 17,29 / 21,82 và 4,71 / 7,29 trên hai nhóm tương ứng. [Kế hoạch](plan.md) · [Bảng](scores.csv).

## Từng sketch

So tên lớp đối thủ vượt tên đúng trên sketch đang xét với đối thủ lấy từ sketch cùng lớp khác nguồn và cùng trạng thái top 1. Không bắt buộc có cặp P461. Mỗi sketch một phiếu. Seed 42, bootstrap theo lớp neo 10.000 lượt, cố định đối chứng.

|Chỉ xét top 1 sai|Ext-1|Ext-2|
|---|---:|---:|
|Có tên để so|2.903 / 3.234|3.128 / 3.980|
|Tên đối thủ thật vượt tên đúng|40,65%|39,74%|
|Đối thủ từ sketch khác|20,35%|22,34%|
|Chênh điểm phần trăm|20,30 [15,21, 24,95]|17,40 [13,05, 22,04]|
|Chênh khi bỏ tọa độ tên lúc tìm đối thủ|17,72 [12,89, 22,22]|16,21 [12,24, 20,42]|

Toàn bộ có tên, sau ghép trạng thái top 1, chênh 6,05 / 6,54. Đối chứng ẩn tên còn 5,33 / 6,00. Sự liên hệ vượt xu hướng nhầm chung theo lớp, chưa xác định nguyên nhân. Tên có điểm cao hơn trong một cặp vẫn có thể nằm sâu trong từ điển. [Thiết kế](single-plan.md) · [Kết quả](single.csv).

Chạy launch.py, fetch.py với P308 offline, rồi report.py và single.py. DD tính lại theo batch lệch +0,00091 / +0,00020 điểm so P376, giữ mốc P376. [Kiểm tra](checks.csv). Không đổi phương pháp hay sử dụng nhãn khi truy hồi.

## Phân rã mAP mất theo sketch

Dùng AP từng sketch DD của P376. Cộng 100 trừ AP theo nhóm rồi chia cho toàn bộ số sketch. Với 2.903 / 3.128 ca top 1 sai có cả hai tên, 1.723 / 1.885 ca vẫn xếp tên đúng cao hơn tên đối thủ. Trong số này 1.370 / 1.574 tên đúng ngoài 32, bao gồm 650 / 823 sau 512. Nhóm thắng cặp nhưng ngoài 32 chiếm 6,26 / 7,06 điểm mAP mất, so với 0,60 / 0,66 điểm khi trong 32. Khi tên đối thủ vượt tên đúng, phần mất là 7,07 / 8,83 điểm. Đây là phân nhóm truy vấn theo một photo sai, không quy toàn bộ AP mất cho một photo hay một từ. Chạy [loss.py](loss.py) sau P458. [Bảng](loss.csv).
