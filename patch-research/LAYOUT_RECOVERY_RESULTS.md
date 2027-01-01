# Vì sao ít truy vấn trắng hơn sau khi ẩn vị trí của photo?

[Giao thức 24868455](LAYOUT_RECOVERY_PROTOCOL.md) · [Mã b0524b72](patchstudy/layout_recovery.py) · [Ext-1](patchstudy/layout_recovery_1.json) · [Ext-2](patchstudy/layout_recovery_2.json)

**Dừng thay thứ tự từ bằng ảnh mất vị trí.** Trong 997 / 671 sketch không có ảnh đúng ở top 200 với P376, bỏ vị trí của photo đưa ít nhất một ảnh đúng trở lại cho 548 / 402 truy vấn. Chỉ 153 / 77 vượt phân vị 95% khi lấy ngẫu nhiên 200 ảnh theo quy mô lớp, tương ứng 27,9% / 19,2% số có lại kết quả. FP đạt 217 / 161. Vẫn có 70 / 43 trường hợp GG vượt mốc mà FP chưa vượt.

B là đầu đọc photo gốc, G dùng vị trí trung bình. Chữ đầu chỉ nguồn thứ tự từ, chữ sau chỉ nguồn dãy xác suất. B45 giảm nghịch nhiệt độ photo đi một nửa, giữ sketch ở 90. Mỗi ô ghi mAP, P@100 hoặc P@200, tỷ lệ trắng top 200 và hạng đầu trung bình tính từ 1.

| Cấu hình | Ext-1 @all | Ext-2 @200 |
|---|---|---|
| BB, P376 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| BG | 74,01 / 80,63 / 4,93 / 58,06 | 72,91 / 70,61 / 3,53 / 26,62 |
| GB | 51,24 / 74,03 / 2,70 / 23,37 | 64,98 / 60,65 / 1,91 / 16,37 |
| GG | 52,78 / 75,41 / 3,69 / 26,53 | 65,84 / 61,11 / 2,85 / 21,02 |
| B45 | 73,75 / 79,23 / 7,00 / 75,98 | 71,47 / 69,72 / 5,36 / 38,96 |
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |

## Chuyển trạng thái so với P376

Mỗi ô lần lượt là số truy vấn có lại kết quả đúng, số vượt mốc, trung vị số ảnh đúng khi có lại kết quả, số lần tìm được ảnh đúng ngay hạng 1 trong nhóm trắng của P376 và số lượt từ vượt mốc rơi xuống trắng.

| Cấu hình | Ext-1 | Ext-2 |
|---|---|---|
| BG | 370 / 94 / 3 / 4 / 6 | 276 / 35 / 2 / 0 / 0 |
| GB | 645 / 136 / 4 / 23 / 2 | 483 / 51 / 3 / 29 / 16 |
| GG | 548 / 153 / 4 / 18 / 9 | 402 / 77 / 3 / 13 / 34 |
| B45 | 206 / 33 / 2 / 8 / 91 | 181 / 20 / 2 / 1 / 81 |
| FP | 602 / 217 / 7 / 83 / 51 | 488 / 161 / 7 / 40 / 91 |

Ở nhóm P376 trắng, GB trừ BG cho tỷ lệ vượt mốc +4,21 [−0,91, +11,60] / +2,38 [−2,74, +7,21] điểm phần trăm. Trên toàn tập, chênh mAP −22,77 [−26,95, −18,61] / −7,93 [−12,70, −3,57]. Trung bình hai thứ tự can thiệp, thay thứ tự từ làm tăng số lớp hiện diện trong 200 kết quả thêm 4,52 / 3,29, giảm mAP 23,21 / 8,71. Trải kết quả rộng hơn đi kèm suy giảm độ chính xác tổng thể.

Khoảng tin cậy ghép lớp 95% từ 10.000 lần lấy mẫu seed 42. Phân vị siêu bội nằm trong 8–14 / 8–20 ảnh đúng theo lớp, dùng dấu lớn hơn nghiêm ngặt. Ảnh trùng được giữ lại, mốc dùng để mô tả độ lớn. Chạy training-free.ipynb trên A100 sau [bốn trạng thái](LAYOUT_ODDS_RESULTS.md). Hoàn nguyên dãy xác suất đúng tuyệt đối. Thay đổi batch sketch và photo của GB cho sai số dưới 2e−15 ở mức embedding. Đây là thí nghiệm chẩn đoán trên hai split phát triển.
