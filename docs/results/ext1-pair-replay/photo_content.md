# Tử số trên photo gồm hai thành phần có ích cho chẩn đoán

[Thiết kế](photo_content-plan.md) · [GPU](../../../experiments/ext1_pair_replay/photo_content.py) · [CPU](../../../experiments/ext1_pair_replay/photo_content_report.py) · [Dữ liệu](photo_content.npz) · [Thống kê](photo_content.txt)

Trên Sketchy Ext‑1 phát triển, xét phần W của [dịch chung ngoài nguồn](partition_ap.md), thay đổi ở từng ảnh đã trừ trung bình trong lớp photo. Giữ cùng nhánh và nền như [phép tách tử số](norm_partition.md). Toàn bộ các thay đổi bên dưới dùng tham chiếu nhiều sketch, có nhãn, chỉ dùng phân tích.

| Tình huống | Đọc đều | Chọn lọc | Chênh và CI 95% |
|---|---:|---:|---:|
| Trước khi đưa hiệu ứng mẫu số vào |1,021|0,870|0,151 [−0,00051, 0,296]|
| Sau khi đưa hiệu ứng mẫu số vào |1,032|0,697|0,335 [0,194, 0,473]|
| Trung bình |1,027|0,784|0,243 [0,097, 0,383]|

Hai phần cộng đúng 1,810329 điểm ở độ chính xác đầy đủ. Tổng khớp từng truy vấn với sai số dưới 10⁻¹⁰. Mỗi phần đều có cận dưới dương nhưng chênh lệch trước khi đưa mẫu số vào còn chứa 0. Theo kế hoạch, chưa đủ bằng chứng cho một thành phần chi phối. Chưa thể suy rằng can thiệp riêng vào routing hay đọc đều sẽ cải thiện phương pháp.
