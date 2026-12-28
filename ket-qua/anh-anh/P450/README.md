# P450 · Hai khái niệm cùng giải thích một vector

Loại theo [kế hoạch](plan.md). Sketch đơn, từ điển 32.875 token, β=90, photo DD giữ nguyên, dot. Mẫu P350 seed 42 với đủ gallery. CI 95% bootstrap ghép cụm lớp, 10.000 lượt.

|Kết quả|Ext-1 @all, n=1.000|Ext-2 @200, n=840|
|---|---:|---:|
|DD|76,423|74,508|
|Biên của cặp|74,311|69,758|
|Chênh so DD|−2,112 [−5,329, 1,885]|−4,751 [−11,232, 0,376]|
|Chỉ đổi thứ tự|73,600|70,004|
|Chỉ khớp thang logit|76,238|74,650|
|Tráo tương tác|70,085|68,573|
|Tên vào / rời top 32|5 / 86|29 / 70|
|Vào từ ngoài 512|0|0|

Bỏ tương tác trả DD đúng từng AP. Tính trực tiếp log biên ở 16 tọa độ trên bốn truy vấn đầu mỗi split cho sai lệch sau khử hằng dưới 0,000024. Đổi thứ tự mà giữ dãy xác suất gốc vẫn không đạt ngưỡng. CI chênh chính có chứa 0, không kết luận giảm có ý nghĩa. Không chỉnh β. Chạy launch.py, fetch.py, report.py với cache P308, P350 và P351. Xem [bảng](scores.csv) và [đối chứng](vs.csv).
