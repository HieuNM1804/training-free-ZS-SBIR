# P1073 · CLS có gửi lại phần thông tin dư thừa cho từng patch?

**Loại trên mẫu.** Dùng 300 / 252 sketch với toàn bộ photo, OpenAI ViT‑B/32 trên Kaggle qua `research.ipynb`. Mỗi lớp 12 sketch. Đối chiếu [kế hoạch](plan.md), [mAP](scores.csv) và [hiệu ứng](effects.csv).

| Cấu hình | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD | 75,37 | 79,13 |
| P376 | 75,18 | 80,06 |
| Bỏ phần song song tại từng patch | 74,94 | 79,68 |
| Đổi hướng với cùng độ lớn | 75,07 | 80,18 |

Chênh so với P376 là −0,25 [−0,49, −0,01] / −0,38 [−1,19, 0,32]. CI95 ghép cụm lớp, seed 42, 10.000 lần. Can thiệp riêng value ở bước đọc cuối bằng cách thay thông tin CLS đã gửi tới patch trong block 10, giữ nguyên attention cuối. Không đủ bằng chứng coi phần song song là nhiễu. Khi đảo thứ tự gallery trong probe, mức thay đổi metric lớn nhất là 0,159 điểm. Xem [audit](rank_audit.csv). Chạy `python report.py ph1073a` và `python rank_check.py` như P1071.
