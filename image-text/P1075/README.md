# P1075 · Khi hai photo cùng chọn từ đứng đầu của sketch

**Loại hướng này trên mẫu.** Truy hồi ViT-B/32 trên Kaggle qua `research.ipynb`. P376 với N49/F49 và 32.875 từ. Mỗi lớp 12 sketch, giữ toàn bộ gallery và mọi bản trùng. Chỉ evaluator dùng nhãn sau khi nhận điểm.

| Đo trên mẫu | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| P376 | 75,185 | 80,057 |
| Tối đa khi đổi chỗ giữa các ảnh có cùng từ đầu với sketch | 75,198 | 80,206 |
| Δ có nhãn | 0,013 | 0,149 |

Giữ nguyên vị trí của tất cả ảnh ngoài nhóm. Ở Ext‑2 xét mọi số hit khả thi. Không dùng oracle để suy luận. Khi bỏ ảnh nguồn khỏi so sánh AUC, chỉ 22 / 46 sketch còn cả hai loại photo trong nhóm. AUC từ độ lệch chuẩn value là 48,14 / 47,64. Chênh so với dịch kênh có CI95 chứa 0. Mẫu nhỏ, chưa thể kết luận về toàn bộ patch. Chỉ số SameWord là biến đánh dấu có nhiều hòa. Không xem nó là phương pháp. Lần a dừng trước chấm vì ghép sai chiều, lần b tách 512 và 768. Chạy `python report.py ph1075b` rồi `python collisions.py`. Xem [đo lường](collisions.csv) và [đồng điểm](rank_audit.csv).
