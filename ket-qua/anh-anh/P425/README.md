# P425 · Độ hữu ích của nhiều từ thay thế

Chẩn đoán có nhãn. Trong 32 từ DD, xếp theo AP với nhãn thật trên nửa A và đo trên nửa B, sau đó đảo chiều. Thứ tự này khác thứ tự CLIP dự đoán. Cố định nhóm 3.253 / 3.910 sketch có tên thật trong từ điển nhưng cả bốn cách đọc P376 đều trượt 32. Từng sketch có trọng số bằng nhau. Chênh AP với DD cùng nửa có CI 95% ghép cặp theo lớp, 10.000 lượt seed 42.

|Hạng theo AP có nhãn|Ext-1|Ext-2|
|---|---:|---:|
|1|+23,08 [19,15, 26,70]|+27,27 [20,40, 33,00]|
|2|+11,47 [8,34, 14,24]|+16,85 [10,11, 22,03]|
|3|+4,39 [1,92, 6,65]|+9,93 [3,40, 14,72]|

Từ thứ hai vượt DD ở cả hai chiều trên 75,65% / 74,43% sketch. Kết quả hạng 1 tái lập P416. Chưa có cơ chế chọn các từ này khi không biết lớp. Không dùng các số liệu này làm mAP toàn gallery. Chạy report.py sau P301, P302, P376. Xem depth.csv.
