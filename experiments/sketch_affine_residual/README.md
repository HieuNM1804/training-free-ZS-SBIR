# P535 · Phần dư so với không gian affine của 32 từ đầu

Loại. Gọi x là vector DD và H là bao affine của 32 vector text đầu tiên. Mỗi head sắp lại 49 trọng số DD theo tích vô hướng của đóng góp value sau chiếu với x − proj_H(x). Sau đó tính lại MLP và LayerNorm và đọc cùng từ điển, β 90. Phép chọn độc lập theo sketch. So với P357, P369 và P405, đây là phép kiểm tra đưa phần dư vào thứ tự attention. Không dùng tên thật khi truy hồi.

|Mẫu 40 sketch mỗi lớp|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Phần dư|74,632|73,448|
|Δ và CI 95%|−1,791 [−2,842, −0,797]|−1,060 [−2,582, 0,341]|
|Tên vào / rơi khỏi top 32|12 / 39|13 / 29|
|Từ ngoài 512 trở lại top 32|1|0|

Chấm trên toàn bộ photo DD, 1.000 / 840 sketch. Đối chứng dịch vị trí kém hơn 1,621 điểm ở Ext-1 nhưng hơn 0,019 ở Ext-2. CI ghép theo lớp 10.000 lượt seed 42. Chạy run.py launch, run.py check và report.py với cache DD P308, P350, P351 và assign525a. Xem scores.csv và checks.json.