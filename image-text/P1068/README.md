# P1068 · Chia vùng nhỏ khi giữ trọng số của patch gốc

**Loại.** Xem [kế hoạch](plan.md), [điểm](scores.csv), [chênh lệch ghép cặp](effects.csv). Chạy `research.ipynb` trên Kaggle, CLIP ViT-B/32 đóng băng, mỗi lớp lấy 12 sketch khác nguồn, nguyên gallery, một từ điển. Cả hai tập phục vụ phát triển.

| Cấu hình | Ext‑1 @all, 300 sketch | Ext‑2 @200, 252 sketch |
|---|---:|---:|
| P376 | 75,185 | 80,057 |
| Giữ xác suất patch cha rồi phân bổ cho bốn vùng con | 75,221 | 79,345 |
| Chênh so với P376, CI 95% ghép lớp | +0,036 [−0,189, 0,268] | −0,712 [−1,795, 0,083] |
| Chênh so với tráo vùng con | +0,179 | −0,213 |

P468 giữ trung bình trước chuẩn hóa. Ở đây, giữ trung bình sau ln_pre và bảo toàn khối lượng patch cha trong attention đầu, để lại 50 token từ sau block đầu. Phép kiểm tra giữ trung bình qua với ngưỡng 0,00002. Chưa có bằng chứng vị trí đúng của vùng con cung cấp tín hiệu hữu ích cho thứ hạng. Không suy rộng sang mọi cách mã hóa chi tiết.

Lần a hết VRAM trên Ext‑1 khi ghép các ma trận cho năm đối chứng. Lần b ghi trực tiếp từng lô vào bộ nhớ cấp sẵn. Ext‑2 hai lần khớp mọi mảng ngoại trừ thời gian. Khi đảo gallery trong probe, các trường hợp đổi hạng ở gần đồng điểm làm thay đổi metric tối đa 0,062 điểm. Xem [audit](rank_audit.csv). Chạy `python report.py ph1068b` và `python rank_check.py` như P1065.
