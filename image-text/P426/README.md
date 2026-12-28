# P426 · Hai từ tốt nhất theo nhãn có bổ sung cho nhau?

Chẩn đoán trên nhóm khó P425. Chọn hai từ trong top 32 DD theo AP có nhãn trên nửa gallery A, chấm ở B và đổi vai. Không dùng kết quả này để suy luận. Hai tọa độ có trọng số bằng nhau, chỉ một tích vô hướng với photo DD. Hai đầu mút chấm riêng trùng P425 trong sai số tối đa 0,000018 / 0 điểm AP. Bootstrap ghép theo lớp trên trung bình hai chiều, 10.000 lần seed 42.

|AP trung bình trong nhóm|Ext-1, 3.253 sketch|Ext-2, 3.910 sketch|
|---|---:|---:|
|Từ tốt nhất|54,926|68,809|
|Từ thứ hai|43,312|58,386|
|Hai từ cùng trọng số|52,784|66,868|
|Hai từ trừ từ tốt nhất, CI 95%|−2,142 [−2,673, −1,553]|−1,941 [−2,663, −1,226]|
|Hai từ trừ kỳ vọng rút đều một trong hai|+3,665 [3,198, 4,104]|+3,271 [2,780, 3,808]|

Bác bỏ giả thuyết hai từ cùng trọng số vượt từ tốt nhất được chọn bằng nhãn. Khi không phân biệt được hai từ và chỉ có thể chọn ngẫu nhiên thì giữ cả hai vẫn có lợi trên trung bình nhóm. Không suy rộng sang trọng số khác hay mAP toàn tập. Lần khởi động đầu không chấm được vì torch.argsort cần tham số dim đặt tên. Đã sửa và chạy lại cả hai split. Chạy launch.py, fetch.py, report.py sau P301, P302, P308 và P376. Xem pairs.csv.
