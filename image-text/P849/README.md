# P849–850 · Hướng lược bỏ và độ sâu xếp hạng

[Thiết kế](plan.md) · [Mã](p849.py) · [Kết quả](results.csv) · [Đổi điểm cắt](cut850.csv)

Loại. Mẫu P767 1.000 / 840 sketch, đủ 17.100 / 12.552 photo. P849 giữ mọi AP DD và P376 của P813, P850 tái tạo từng điểm P849 rồi chấm thêm ở điểm cắt đối diện. Zero-data từng ảnh, một từ điển 32.875, không chỉnh β. CI ghép theo lớp 10.000 lần seed 42.

| Δ so với P376 cùng mẫu | Ext‑1 | Ext‑2 |
|---|---:|---:|
| @all |+0,559 [0,217, 0,951]|+0,213 [−0,518, 0,878]|
| @200 |+0,132 [−0,195, 0,469]|−0,616 [−1,834, 0,242]|
| @200 trừ @all |−0,428 [−0,748, −0,153]|−0,829 [−1,417, −0,412]|

Ext‑2 sửa 8.766.084 cặp thứ tự và phá 4.448.439 cặp so với P376. Trong top 200 có 3.666 ảnh đúng đi vào và 4.429 đi ra, tính theo lượt truy vấn. Khoảng tin cậy chênh mAP chính chứa 0. Chênh lệch giữa hai cách chấm âm trên cả hai split. Không suy rộng sang các thuật toán khác. Dùng build.py và build850.py rồi transfer.py abd630 p849 launch, fetch.py p849, lặp với p850. Chạy report.py và report850.py.
## P851 · Độ nhạy theo lớp

[Bảng từng lớp](byclass851.csv). Riêng songbird có 47 lượt ảnh đúng vào và 898 ra, chênh −851 so với −763 toàn mẫu Ext‑2. Khi bỏ mỗi lần một lớp để kiểm tra độ nhạy, chênh số lượt đúng Ext‑2 dao động từ −994 đến +88, nhưng chênh mAP@200 luôn trong [−0,765, −0,114]. Hai đại lượng không đồng nhất. Dùng đủ lớp cho kết luận và không đổi prompt theo tên lớp. Chạy report851.py sau report850.py.
