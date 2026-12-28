# P408 · Phản ứng dọc và vuông góc với cập nhật attention

Hậu kiểm 1.000 / 840 sketch, mỗi sketch 11 block × 49 patch và CLS. Đại lượng b là hiệu hai đầu ra MLP khi có và không có cập nhật attention a tại cùng đầu vào block. Đặt t=⟨a,b⟩/‖a‖² và u=‖b‖²/‖a‖². Mức tăng năng lượng tương đối của a+b so với a bằng (2t+t²) + (u−t²). Vế đầu đo phần dọc a, vế sau đo phần vuông góc. Lấy trung bình đều theo token và block trên mỗi sketch rồi bootstrap 10.000 lần theo lớp, seed 42.

|Đại lượng|Ext-1|Ext-2|
|---|---:|---:|
|Patch có t âm|92,538%|92,745%|
|Patch có tổng năng lượng giảm|0,0705%|0,0771%|
|Năng lượng tăng theo hướng a ở patch|−0,4064|−0,4087|
|Phần vuông góc ở patch|2,1149|2,1293|
|Phần vuông góc trừ phần dọc|2,5213 [2,4972, 2,5457]|2,5380 [2,5146, 2,5622]|
|Phần vuông góc ở CLS|0,3592|0,3597|

Tăng chuẩn ở đây đi cùng đổi hướng. Không có bằng chứng đây là nhiễu có hại. Không so với photo, không có điểm truy hồi mới. R của CLS lệch P407 tối đa 3,18e−6, mọi R gộp của patch nằm trong khoảng kiểm tra. Chạy start408.py vec408a, measure.py. Xem components.csv.
