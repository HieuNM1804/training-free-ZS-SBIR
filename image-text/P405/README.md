# P405 · Thay thứ tự patch trong từng head

Đối chứng trên 1.000 / 840 sketch P350 và toàn gallery, cùng CLIP, photo DD và dot. Lấy thứ tự 49 patch theo query tự nhiên tại mỗi head nhưng giữ dãy attention đã sắp của DD. Chênh lệch tối đa giữa các dãy cần giữ là 1,20e−7. AP của DD khớp P350 trên từng sketch. Bootstrap ghép theo lớp 10.000 lượt, seed 42.

|Thay đổi so với DD|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Chỉ thay thứ tự|+0,248 [−0,206, 0,691]|+0,431 [−0,466, 1,274]|
|Chỉ thay dãy logit|−0,251 [−0,771, 0,244]|+0,093 [−1,105, 1,017]|
|Thay cả hai|−0,185 [−0,861, 0,517]|+0,302 [−1,134, 1,576]|
|Tráo ngẫu nhiên|−6,939 [−10,702, −3,731]|−3,846 [−7,847, −0,344]|

Chỉ thay thứ tự tăng ròng 3 / 12 tên trong top 32 và không đưa được tên ngoài 512 vào 32. Chênh hiệu ứng thứ tự trừ dãy logit là +0,499 [0,046, 1,013] / +0,337 [−0,747, 1,690]. Không xác nhận ưu thế trên cả hai tập. Loại, không tuning. Tái lập bằng start405.py ord405a, measure.py và effects.py sau P350 và P351.
