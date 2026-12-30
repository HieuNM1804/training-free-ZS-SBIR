# P995 · Ảnh sai có thực sự vượt lên?

P994 chọn các lớp sai có tỷ lệ đảo tăng trên nửa gallery đối diện. Trên nửa đang chấm, ghép cùng ảnh đúng và phân rã theo P984. Chuyển từ cosine N49/F49 sang P376 cho các thay đổi sau theo điểm AP mất, trên 1.000 / 840 sketch. Giá trị dương là bất lợi.

|Thành phần|Ext‑1|Ext‑2|
|---|---:|---:|
|Số ảnh sai đứng trước cùng ảnh đúng|+7,613 [3,529, 12,580]|+5,361 [2,826, 8,215]|
|Trọng số theo hạng|−3,110|−1,850|
|Ảnh đúng ra vào cutoff|0|+1,434|
|Tổng|+4,504|+4,945|

Sau đối chứng độ khó của sketch và tráo cùng lớp khác nguồn, phần do số ảnh sai đứng trước còn +7,858 / +4,263. Hai nửa gộp trong từng truy vấn trước khi bootstrap cụm lớp 10.000 lượt seed 42. Sai số tái lập dưới 2e−7. Đây là hậu kiểm có nhãn, không phải mức cải thiện, không suy rộng sang mọi ảnh. Các lớp sai khác được lợi nhiều khi dùng text. Không dùng kết quả này để chọn lớp hay ảnh khi truy vấn.

[Đăng ký](plan.md) · [Bảng](effects995.csv) · [Tái lập](report995.py).
