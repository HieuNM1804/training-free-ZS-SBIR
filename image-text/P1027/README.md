# P1027 · Tên đúng đóng góp bao nhiêu và giải thích được gì?

Trên toàn bộ hai tập, worker chỉ nhận RGB và trả S cùng các xác suất từ. Sau khi chấm P376, evaluator dùng nhãn để trừ q[t] p[t] khỏi S cho đúng tên t. Không chuẩn hóa lại. 1.074 / 1.630 truy vấn thiếu ánh xạ giữ nguyên. Đây là phép can thiệp hậu kiểm có nhãn. Không dùng nó để truy hồi.

|Tập|P376|Sau bỏ tên|Δ mAP và CI 95%|Δ nếu tên ngoài 32|
|---|---:|---:|---:|---:|
|Ext-1 @all|76,4422|66,3014|−10,1408 [−15,148, −5,647]|−9,5280|
|Ext-2 @200|75,3219|69,7593|−5,5627 [−9,135, −2,632]|−5,2548|

Giữ 1.000 / 1.508 truy vấn đích của P1025, so chênh AP tuyệt đối giữa hai bản vẽ cùng nguồn có hạng tên xa trừ gần. Hạng cố định theo P376. Trước khi bỏ tên, chênh lệch là 21,504 / 19,169. Sau khi bỏ tên còn 14,333 [8,818, 21,184] / 13,750 [8,954, 20,800]. Hiệu so với nửa mức gốc là 3,581 [−1,075, 8,334] / 4,166 [0,337, 8,331]. Không qua ngưỡng đã đăng ký trên cả hai tập. Vẫn có liên hệ ngoài đóng góp trực tiếp của tên. Chưa tách từ gần nghĩa, độ khó, và ảnh hưởng chung của mẫu số softmax. Không dùng kết quả để khẳng định hiệu quả sửa tên.

[Đăng ký](plan.md) · [Bảng](results.csv) · [Chấm](p1027.py) · [Hậu kiểm](report1027.py). T4 531,61 / 406,94 giây. Khớp toàn bộ hạng tên P376. Sai số AP gốc so P1014 dưới 2,04e-7. Ghép lớp 10.000 lượt seed 42. Hoàn toàn trên hai tập phát triển.
