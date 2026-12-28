# P414 · Hướng và độ dài của key so với tiền tố

Mẫu 1.000 / 840 sketch, gallery đầy đủ. Giữ nguyên CLIP, DD photo, dot, β=90 và từ điển 32.875 từ. Mỗi head lấy g bằng trung bình key 5 token tiền tố, d là key danh từ trừ g và m là trung bình d trên từ điển. Thay độ dài bằng ‖m‖ hoặc hướng bằng hướng m ở cạnh 5 → 6,7. CI ghép cặp theo lớp 95%, 10.000 lần seed 42.

|Thử nghiệm|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Chỉ thay độ dài|72,368|73,776|
|Chỉ thay hướng|76,146|72,976|
|Thay cả hai|72,955|72,955|
|Tráo độ dài|76,170|74,155|

MVP thay độ dài thêm 53 / 71 tên vào 32, mất 6 / 2, cứu 1 / 3 từ ngoài 512. Chênh mAP −4,055 [−6,344, −1,980] / −0,732 [−6,625, 3,192]. Loại. Hiệu ứng Shapley của độ dài −3,623 / −0,376, của hướng +0,155 / −1,177. Không có bằng chứng độ dài chi phối cả hai split.

Đối chứng thay cả hai cho text bank và logit trùng P412. Lần kiểm tra đầu thất bại ở AP@all của 29 / 19 sketch, tối đa 0,000826 / 0,000297 điểm AP. Khác biệt đầu tiên giữa hai vị trí trong lô là softmax, tối đa 2,38e−7 / 1,79e−7. Tính riêng mỗi hàng cho xác suất trùng, sao chép cùng xác suất cho điểm trùng. Chạy lại đúng vị trí khớp từng AP của cả P412 và P414. AP@200 và chỉ báo trúng tên ở 32 khớp. Thay đầu mút P412 vào phân rã không đổi kết quả tới 5 chữ số thập phân.

Tái lập sau P351 và P412 bằng launch.py, fetch.py, report.py, lần lượt các cặp launch và fetch có tiền tố rows_, pair_, trace_, rồi parts.py. Xem scores.csv, parts.csv, drift0.json và drift1.json.
