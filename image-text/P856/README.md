# P856 · Toàn bộ truy vấn với 601 tên

[Thiết kế](plan.md) · [Kết quả](results.csv) · [Câu](../P852/words.json)

Mỗi biến thể sửa một câu riêng. Mỗi truy vấn xuất hiện đúng một lần khi ghép P852, P853 và phần bù P856. Ext‑1 có 14.179 truy vấn, 2.500 nguồn. Ext‑2 có 12.694 truy vấn, 2.100 nguồn. Các nguồn ở phần bù có trong quá trình thăm dò trước. Đây là chẩn đoán có nhãn, không dùng công nhận goal. Giữ đủ gallery và ảnh trùng. Không khẳng định tách trùng theo byte.

|Lớp, đổi sketch|n|Δ AP lớp|Đóng góp lớp vào mAP|Đóng góp lớp khác|Δ mAP|
|---|---:|---:|---:|---:|---:|
|parrot|552|+2.633|+0.1025|-0.1003|+0.0022|
|snail|590|-9.640|-0.4011|+0.1969|-0.2042|
|window|554|+6.371|+0.2780|-0.2657|+0.0123|

Mỗi đóng góp là tổng chênh AP của nhóm chia số truy vấn toàn tập. Các CI ghép lớp 10.000 lần seed 42 đều chứa 0 cho ba chênh mAP trên. Chạy report.py để tái lập. Xem cột complement riêng cho các nguồn khác P852–853.
