# P121 · Ảnh sai lặp giữa các lớp sketch

CLIP gốc ưu tiên cùng một số photo sai trên nhiều lớp truy vấn. Khi thay bằng FP, chỉ số lặp tuyệt đối giảm 5,622 [4,575, 6,602]. Chưa xác định phép tính gây lỗi. P122 kiểm tra từng thành phần ở block 12.

|Cách đọc|@all|@200|Thật trừ nền [CI95]|% tổn thất|Chuẩn hóa [CI95]|
|---|---:|---:|---:|---:|---:|
|CLIP|30.161|42.341|5.749 [4.687, 6.747]|8.194|12.984 [10.581, 15.691]|
|FP|69.159|77.421|0.127 [0.079, 0.186]|0.412|1.449 [1.181, 1.760]|
|Qproj|70.186|78.325|0.090 [0.054, 0.134]|0.299|1.089 [0.874, 1.321]|
|P01|70.326|78.678|0.090 [0.055, 0.134]|0.303|1.127 [0.908, 1.377]|
|Psham|70.353|78.495|0.092 [0.056, 0.137]|0.309|1.132 [0.916, 1.398]|

Đối chiếu hai lớp sketch khác nhau. Một bên cho phân bố tổn thất 1/(Rr) theo ID ảnh sai, bên kia cho xác suất từng ảnh sai lọt top 200. Nhân vô hướng rồi trừ kỳ vọng tráo ID trong từng lớp photo, nhân 100. Giữ lần lượt từng bên của CLIP, mức giảm vẫn dương, 5,387 và 5,454. Các số này không cộng thành gain mAP.

Phân tích bổ sung chia mỗi phân bố cho tổng riêng rồi nhân tích vô hướng đã trừ nền với 17.100. Giá trị 12,984 là độ lặp dư theo đơn vị 1/17.100. Chỉ dùng sau chấm. Đây là chẩn đoán trên 25 lớp Ext‑1 đã khảo sát. Giữ nguyên ảnh trùng. Khác lớp vẫn có thể gần nghĩa. Bootstrap ghép theo lớp 10.000 lần, seed 42.

[Khóa và tiền lệ](plan.md) · Đối chứng chéo (tệp cục bộ) · Chuẩn hóa (tệp cục bộ) · [Worker gốc](../P120/validation.json). Chạy nhánh `research/visual-photo-recurrence` bằng `overlap.py` và `scale.py` sau khi có hai tệp obs. Thời gian hai phần 343 và 340 giây, sai số AP dưới 2 × 10⁻⁷.
