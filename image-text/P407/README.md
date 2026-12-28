# P407 · Phản ứng MLP khi thay đổi đầu vào attention

Pilot 1.000 / 840 sketch, đủ gallery, 11 block mỗi sketch. Đặt a là cập nhật attention, b=m(x+a)−m(x) là thay đổi do MLP ngay sau nó. R=1−‖a+b‖²/‖a‖². Với patch, tính chuẩn gộp 49 token. R dương khi MLP làm giảm độ lớn thay đổi. Không được suy từ R gộp sang từng patch.

|Thước đo|Ext-1|Ext-2|
|---|---:|---:|
|R dương trên khối patch|0 / 11.000|0 / 9.240|
|R dương ở CLS|34,30%|34,76%|
|Bỏ attention và tính lại MLP so với DD|−21,21|−20,70|
|Tính lại MLP trừ giữ nguyên MLP|−7,92 [−9,56, −6,28]|−6,50 [−8,42, −4,52]|
|Tính lại MLP trừ giữ nguyên MLP và ghép chuẩn|+8,87 [6,91, 10,84]|+9,11 [6,40, 11,81]|

Bác giả thuyết hơn cả hai đối chứng. Hướng và độ lớn của đáp ứng đi kèm nhau. CI ghép cặp theo lớp, 10.000 lần seed 42 sau khi lấy trung bình đều qua 11 block. DD lệch P350 trung bình 0,000103 / 0,000094 điểm AP, tối đa 0,00545 / 0,00848. Phiên react407a ghi đè biến mô hình, lỗi trước khi trích xuất. Dùng start407.py react407b, measure.py sau P350, P351. Xem effects.csv và blocks.csv.
