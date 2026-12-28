# P08 · Z, 14.179 sketch unseen, 25 lớp

Kết quả mô tả, mẫu dùng chung mọi lớp. Khoảng bootstrap riêng từng chênh lệch, 10.000 lượt lấy mẫu lớp, seed 42.

|Sketch|Photo|mAP@all|Δ với Z|CI 95%|Ảnh đúng @200/sketch|
|---|---|---:|---:|---:|---:|
|short|short|75.1010|+0.0000|+0.0000 ; +0.0000|159.780|
|short|shape|74.6507|-0.4503|-1.8097 ; +0.9353|158.481|
|short|plain|75.7472|+0.6462|-0.0779 ; +1.4520|160.195|
|short|light|74.5260|-0.5750|-1.3786 ; +0.1710|159.354|
|shape|short|74.6226|-0.4784|-2.3973 ; +1.5229|158.204|
|shape|shape|73.0312|-2.0698|-4.5248 ; +0.2052|155.374|
|shape|plain|75.2241|+0.1231|-1.7227 ; +1.9929|158.730|
|shape|light|74.0769|-1.0241|-2.8917 ; +0.9023|157.829|
|plain|short|74.6253|-0.4757|-1.4546 ; +0.4831|159.034|
|plain|shape|73.9755|-1.1255|-2.7580 ; +0.4229|157.357|
|plain|plain|75.1718|+0.0708|-0.9535 ; +1.0386|159.183|
|plain|light|74.0022|-1.0988|-2.0894 ; -0.0903|158.568|
|ink|short|74.2748|-0.8262|-2.0987 ; +0.3257|156.932|
|ink|shape|73.9766|-1.1244|-2.6946 ; +0.3720|156.055|
|ink|plain|74.9621|-0.1389|-1.5681 ; +1.2771|157.433|
|ink|light|73.8182|-1.2828|-2.5575 ; -0.0561|156.583|

`short` là câu gốc. `shape` thêm đường bao, tỉ lệ và bố cục bộ phận; `plain` thêm câu trung tính; `ink` thêm nét đen nền trắng; `light` thêm toàn bộ chủ thể dưới ánh sáng tự nhiên.

SHA256 paired.npz: b6eba5a23b386adb3bb36bd4f49396c5bb6b1944b212ac0b83dab1850deaab61
