# P1069 · Vùng do từ đề xuất có được xác nhận trước MLP 10?

**Loại.** Chạy qua research.ipynb, CLIP B/32 đóng băng, toàn gallery, 12 sketch mỗi lớp. Hai split đều là dữ liệu phát triển. [Giả thuyết](plan.md), [điểm](scores.csv), [chênh lệch](effects.csv).

| Điều kiện | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD | 75,37 | 79,13 |
| P376 | 75,18 | 80,06 |
| Chọn vùng bằng thông tin trước MLP | 66,68 | 69,36 |
| Tráo vị trí 49 patch | 66,02 | 65,73 |

Chênh so với P376 là −8,50 [−12,71, −4,98] / −10,69 [−14,36, −7,23]. So với tráo vị trí là +0,66 [−2,19, 3,36] / +3,63 [−1,77, 8,35], CI 95% bootstrap lớp. Hai trạng thái cùng một đường truyền có thể phụ thuộc nhau. Chưa có bằng chứng dùng trạng thái trước MLP đủ để chọn đúng. Khi đảo thứ tự gallery trong probe, thay đổi metric tối đa 1.00000 điểm. Xem [audit](rank_audit.csv). Tái lập báo cáo bằng `python report.py ph1069a` và `python rank_check.py` như P1068.
