# P1078 · Thông tin ở các hạng 33–512 của DD

**Hậu kiểm có nhãn.** Đọc lại từng vector DD trong P1066 trên Kaggle qua `research.ipynb`. Cả 1.840 sketch có cùng tập 32 ID với P301. Giữ thứ tự P301 vì có một trường hợp khác thứ tự. Chọn một từ bằng AP lớp đúng trên một nửa gallery P302 và đo trên nửa kia, lấy trung bình hai chiều. Chỉ phân tích sau truy hồi.

| Mẫu dưới 50 AP ở 35 cấu hình | Ext‑1, n=136 | Ext‑2, n=92 |
|---|---:|---:|
| 32 từ của sketch | 44,34 | 55,38 |
| 512 từ của sketch | 79,67 | 73,89 |
| Thay 480 từ sau bằng từ của sketch khó khác lớp | 65,96 | 60,65 |
| Chênh, bù đủ 512 ID khác nhau và cân bằng lớp cho từ | 14,06 | 12,68 |

CI95 của chênh đã cân bằng là [9,06, 18,95] và [8,11, 17,76], bootstrap lớp truy vấn giữ cố định nhóm cho từ. Phép đo phụ thuộc vào lớp và nhóm được xác định bằng AP. Không chuyển các con số thành mAP phương pháp hay suy ra khả năng nhận dạng instance. Chạy `python audit.py` và `python controls.py` cùng tham số `--v114` như P1077. [Kết quả](summary.csv) và [đối chứng](controls.csv).
