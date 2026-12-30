# P1066 · Tách miền tham chiếu khỏi cách chọn truy vấn khó

**Bác giả thuyết chính của [kế hoạch](plan.md).** AUC sketch–sketch trừ sketch–photo, đơn vị điểm phần trăm, cùng cặp nguồn đối chứng. ViT-B/32 đóng băng. Chạy `research.ipynb` trên Kaggle. 40 nguồn khác nhau mỗi lớp, 1.000 / 840 sketch. Từng sketch truy hồi độc lập toàn bộ gallery gốc. Chỉ khi worker đã trả điểm và thoát, đối chiếu bằng 12 nguồn mỗi lớp để chọn lớp nhiễu, 28 nguồn khác để đo, loại chính nguồn của neo khỏi phép so chẩn đoán. Không loại ảnh trong truy hồi. AUC khác mAP.

| Đối thủ do P376 chọn, toàn mẫu | Ext‑1 | Ext‑2 |
|---|---:|---:|
| CLIP | 10,22 | 13,35 |
| FP | 1,45 | 2,35 |
| N49/F49 cosine | 5,48 | 7,06 |
| P376 | −1,19 | −4,09 |

Nếu chọn cả độ khó lẫn đối thủ bằng P376, trên nhóm có AP tập chọn dưới 50, AUC P376 chênh 14,96 / 11,89. [Hậu kiểm](selectors.csv) đổi cả hai sang FP được 2,55 [−3,24, 8,26] / 3,09 [−4,44, 12,08]. Các nhóm đã thay đổi. Không quy chênh lệch ban đầu cho lệch miền phổ quát. CI95 bootstrap lớp neo, 10.000 lần seed 42, có điều kiện trên các nguồn tham chiếu.

Xem [kiểm tra](checks.csv) và [thay đổi thứ hạng](rank_audit.csv). Đảo thứ tự gallery gây đổi hạng tại đồng điểm, ảnh hưởng metric dưới 0,031 điểm trong kiểm tra. `python report.py ph1066a`, `python rank_check.py` và `python selectors.py` đọc kết quả. `collect.py` dùng sau khi chạy Kaggle để lấy đối chứng chọn nhóm.
