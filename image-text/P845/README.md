# P845 · Thay thế từ bằng cặp tham chiếu

[Thiết kế](plan.md) · [Mã Kaggle](p845.py) · [Bảng](results.csv) · [Hậu kiểm](report.py)

**Loại.** Điều kiện D có 83 lớp tham chiếu tách biệt. Hai chiều của mỗi cặp dùng cho moment đóng. Khi chấm chỉ dùng một sketch RGB. Không dùng ID cùng nguồn của tập phát triển. Cả bốn cột baseline khớp từng giá trị với P630. Hai GPU tính trùng bảng 83 lớp kiểm tra chéo. Sai lệch KD lớn nhất 1,79e−7. Khoảng tin cậy ghép theo lớp 10.000 lượt, seed 42.

| Điểm mẫu | Ext‑1 @all, 1.000 sketch | Ext‑2 @200, 840 sketch |
|---|---:|---:|
| CLIP gốc |30,605|34,949|
| FP thuần ảnh |70,151|64,679|
| DD |76,423|74,508|
| P376 |76,238|74,810|
| P845 |69,166|66,145|
| Giữ xác suất từng từ nhưng bỏ quan hệ thay thế |68,708|65,094|
| Đổi nguồn cùng lớp |66,849|64,632|

Chênh P845 so với P376 là −7,07 [−9,26, −4,95] / −8,66 [−12,21, −5,20]. So với bỏ quan hệ thay thế là +0,46 [−0,95, 1,64] / +1,05 [−0,58, 2,60]. Dịch chuyển TV trung bình 0,330 / 0,320. Trên lớp tham chiếu giữ lại luân phiên, xác suất cho từ riêng của bản vẽ thứ hai trong top 32 giảm từ 0,927% còn 0,717%. Khớp hai phân bố theo mức giữ tối đa không đủ để khôi phục chi tiết bị lược. Không thử giảm lượng chuyển để cứu điểm.

Từ cache P630 ở Kaggle offline chạy `python transfer.py abd630 p845 launch`, `python fetch.py p845`, `python report.py` với đường dẫn bridge như P829. Lưu bảng bootstrap trong results.csv.
