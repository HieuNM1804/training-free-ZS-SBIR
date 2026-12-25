# P188 · Hai MLP cuối khuếch đại chênh lệch biên lớp giữa bản vẽ cùng nguồn

Dùng đầu đọc FP ở cả hai miền. C là cosine trung bình với ảnh cùng lớp trừ ảnh khác lớp, bỏ đóng góp của chính ảnh nguồn. I là biên ảnh nguồn so với các ảnh cùng lớp còn lại. D là hiệu bản AP cao trừ bản AP thấp. Các giá trị sau tính theo cosine.

|Tầng|D(C) chọn theo Psham|D(C) chọn theo CLIP gốc|
|---|---:|---:|
|Sau block 9|0,0628|0,0743|
|Sau attention 10|0,0611|0,0737|
|Sau MLP 10|0,1617|0,1902|
|Sau attention 11|0,1318|0,1581|
|Sau MLP 11|0,2119|0,2351|

Trên 10.490 cặp thuộc 1.557 nguồn, tổng hai thay đổi tại MLP là +0,1807 [0,1460, 0,2225] cho C và +0,0089 cho I. Khi chọn 6.093 cặp bằng CLIP gốc, tổng cho C là +0,1936. H1–H5 đạt riêng lẻ. Hai lần chọn cùng dùng Ext‑1. Chênh lệch lớn không chứng minh MLP làm giảm AP. Đổi cả hai miền cũng thay độ dài hiệu giữa các vector đơn vị.

Tái lập audit.py trên 142 đoạn P144, rồi check.py với P186. Đã sửa lỗi dùng số sketch thay số photo trong mẫu số AP trước khi tính các hiệu. Tái tạo 17.100 ảnh, sai số tối đa 2,05e−7. Bootstrap ghép 25 lớp, 10.000 lượt seed 42. [Khóa](plan.md) · [Dữ liệu](source.json) · [Kết quả](decision.json)
