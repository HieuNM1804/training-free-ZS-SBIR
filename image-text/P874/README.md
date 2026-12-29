# P874 · Phần đối nghịch nào phụ thuộc vào ảnh?

[Thiết kế](plan.md) · [Kết quả](effects.csv) · [Từng head](head.csv). Hậu kiểm, không dùng các thống kê để chấm. So hai thay đổi của CLS trong không gian logit text sau trừ trung bình, cùng cách tính P873. Cột đổi cặp là trung bình chính xác qua mọi cặp có thứ tự khác chỉ số, cùng miền và cùng head. Đếm cả photo trùng. Tính riêng từng split. Bootstrap ghép cụm lớp 10.000 lượt seed 42. Không có lấy mẫu ngẫu nhiên cặp ảnh.

|Miền|Đúng ảnh|Đổi cặp|Cùng lớp, khác chỉ số|Khác lớp|
|---|---:|---:|---:|---:|
|Ext‑1 sketch|−0,449|−0,253|−0,338|−0,249|
|Ext‑2 sketch|−0,452|−0,255|−0,336|−0,251|
|Ext‑1 photo|−0,486|−0,204|−0,317|−0,199|
|Ext‑2 photo|−0,487|−0,203|−0,325|−0,196|

Cùng ảnh trừ đổi cặp của sketch là −0,196 [−0,203, −0,182] / −0,197 [−0,201, −0,183]. Ảnh khác vẫn có đối nghịch, nên không thể suy ra mức thiếu bằng chứng ở một ảnh từ dấu của cosine. Head 8 theo chỉ số từ 0 có cosine dương ngay cả khi đổi cặp ở Ext‑1. Hai thay đổi đã đối nghịch trước MLP và phép chiếu. Phải đo xem hướng đối nghịch có chứa thông tin lớp có thể truyền qua miền không. Không suy ra hạng từ cosine này.
