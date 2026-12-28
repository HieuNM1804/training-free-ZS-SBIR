# P89 · Sai trùng ảnh vượt mức do cùng nhầm lớp

[Khóa giả thuyết](P89-independent-review.md) · [Số liệu](p89/verified.txt) · [Bằng chứng 24 trường](p89/verified-fields.json). Sketchy Ext-1 14.179 sketch. Tệp ghép không tải đầy đủ do gián đoạn, thay bằng kiểm tra từ xa SHA của toàn bộ NPZ và đối chiếu từng mảng trừ thời gian qua dtype, shape và SHA với P86. Mảng null89.npy tải đủ, khớp mã băm. Tính lại thống kê bằng mảng P86 giống hệt. Đây là chẩn đoán cùng giao thức có hòa điểm KD.

|Dải Z|Trùng ảnh thật|Tráo trong lớp|Vượt nền (điểm AP)|CI 95%|
|---|---:|---:|---:|---:|
|1–200|51,72%|39,67%|0,1094|0,0868–0,1323|
|201–1.000|55,98%|46,96%|0,5563|0,4549–0,6634|
|1.001–hết|63,33%|58,08%|0,9372|0,7217–1,1835|
|Sau 200|61,44%|55,22%|1,4935|1,2014–1,8174|

Phần vượt nền dương 25/25 lớp, bỏ lần lượt mỗi lớp còn 1,4216–1,5311 điểm sau 200. Cùng nhầm lớp giải thích phần lớn lỗi chung. 1,4935 điểm không phải mức mAP thu hồi được. Chưa loại trừ một số ảnh sai thường hút điểm cao. P92 kiểm tra cơ chế bên trong CLIP, không gán toàn bộ phần dư cho MLP.
