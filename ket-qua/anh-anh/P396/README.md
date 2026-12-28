# P396 · Chuẩn nội dung patch và mã vị trí ở ln_pre

Bác bỏ việc loại tương tác này để tăng AP. Pilot 40 sketch/lớp, 1.000 / 840 sketch P350 với photo DD và dot. Seed 42, CI 95% ghép theo lớp 10.000 lần. Tất cả số liệu là hậu kiểm trên mẫu.

|Thay đổi ở sketch|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Xấp xỉ theo năng lượng E|73,927|69,153|
|Phần dư F|76,416|74,510|
|Hiệu chỉnh vị trí D = E + F|73,948|69,189|
|D tráo kênh cùng chuẩn|74,463|73,274|

Trung vị 1−‖F‖²/‖D‖² đạt 99,99747% / 99,99749%. Đây là độ khớp của vector hiệu chỉnh vị trí, không đo phần phương sai của AP. Sai số cộng lại tối đa 4,77e−7. D trùng từng AP của nhánh vị trí ở P395. Phân bổ Shapley cho E là −2,482 [−4,337, −0,898] / −5,338 [−8,345, −2,730] điểm, cho F là +0,007 [−0,008, +0,023] / +0,019 [−0,014, +0,060].

D so với một lần tráo kênh cùng chuẩn là −0,515 [−2,583, +1,397] / −4,085 [−7,554, −0,707]. Không đủ chứng cứ cho tác động riêng của hướng trên cả hai tập. Kết quả không chứng minh LayerNorm gây thất bại của DD. Không tinh chỉnh.

Tái lập từ môi trường P395 bằng start396.py row396a, measure.py và parts.py. Xem geometry.csv, scores.csv và parts.csv.
