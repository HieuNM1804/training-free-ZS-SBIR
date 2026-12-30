# P1076 · Để từng photo chọn cách đọc sketch

**Loại.** Mỗi photo F49 chọn từ có xác suất lớn nhất trong 32 đề xuất DD của sketch. Giữ xác suất từ đề xuất ở mốc DD, phân bổ phần còn lại theo đề xuất rồi tính một tích vô hướng. Không dùng ảnh khác. Pilot 12 sketch mỗi lớp, toàn gallery, `research.ipynb` trên Kaggle GPU.

| Điều kiện | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD | 75,37 | 79,13 |
| P376 | 75,18 | 80,06 |
| P1076 | 71,04 | 75,80 |
| Tráo đề xuất | 70,75 | 74,81 |

[Chênh với P376](effects.csv) −4,15 / −4,26. CI95 ghép lớp so với tráo đều chứa 0. Lần b truyền trực tiếp ID từ đề xuất. `python replay.py` kiểm tra hai lần, `python report.py ph1076b` kiểm tra các mốc. Đảo gallery trong probe có hòa, thay đổi metric tối đa 0,50 điểm.
