# Bố cục bất đối xứng giữa sketch và photo

[Giao thức f6e158cf](LAYOUT_ODDS_PROTOCOL.md) · [Mã hóa photo 4b493471](patchstudy/layout_photo.py) · [Chấm 87e4fc0a](patchstudy/layout_odds.py) · [Ext-1](patchstudy/layout_odds_1.json) · [Ext-2](patchstudy/layout_odds_2.json)

**Loại điểm tương tác log bốn trạng thái.** So với P376, mAP giảm 32,30 [25,69, 39,27] / 13,02 [7,72, 19,24] điểm. So với FP, chênh −25,02 [−32,03, −18,15] / −2,39 [−10,50, +5,08]. Mỗi ô dưới đây ghi mAP, P@K, phần trăm truy vấn trắng top 200 và hạng trung bình photo đúng đầu tiên. K lần lượt 100 và 200. Mọi hạng bắt đầu từ 1.

| Cách chấm | Ext-1 @all | Ext-2 @200 |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| P376, K11 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| Ẩn bố cục photo, K10 | 52,78 / 75,41 / 3,69 / 26,53 | 65,84 / 61,11 / 2,85 / 21,02 |
| Ẩn bố cục sketch, K01 | 19,94 / 17,92 / 44,44 / 563,91 | 23,99 / 22,01 / 34,05 / 346,55 |
| Ẩn cả hai, K00 | 14,38 / 16,33 / 27,08 / 277,57 | 22,57 / 19,67 / 20,60 / 180,63 |
| K11 chia K01 | 71,54 / 78,15 / 8,33 / 107,02 | 70,23 / 68,09 / 7,02 / 65,76 |
| K11 chia K10 | 50,56 / 76,36 / 3,96 / 26,56 | 68,97 / 62,51 / 2,03 / 15,50 |
| Bỏ hạng bù K00 | 37,43 / 63,40 / 8,10 / 98,96 | 58,59 / 49,67 / 6,79 / 69,98 |
| Hai trạng thái 0 đều là ảnh trắng | 73,74 / 81,83 / 6,31 / 88,70 | 73,84 / 71,35 / 4,72 / 33,55 |
| Tương tác bốn trạng thái | 44,14 / 69,54 / 4,36 / 37,22 | 62,30 / 55,76 / 1,80 / 14,73 |

Phần hiệu chỉnh ưu tiên ảnh đúng ở 46,27% [41,59, 51,02] và 47,58% [43,77, 51,76] cặp sát điểm khác từ trội tại tám biên đầu của P376, cân bằng hai hướng. CI ghép lớp 95%, 10.000 lần, seed 42. Hai split đều dùng để phát triển.

## Diễn giải

Ẩn bố cục làm giảm mAP nhiều hơn ở sketch. Hai nhánh Q và B cũng có cách đọc khác nhau, nên chưa thể quy hoàn toàn chênh lệch cho miền ảnh. Khi ẩn bố cục riêng trên photo, số lớp trung bình trong top 200 tăng từ 2,56 lên 6,79 và 3,31 lên 6,24. Số photo đúng trung bình lại giảm từ 163,68 xuống 143,06 và 146,57 xuống 122,22. Việc ít gặp một danh sách sai hoàn toàn có thể chỉ do kết quả phân tán rộng hơn. Cần xét số lượt trúng vượt ngẫu nhiên và mức chuyển hạng của nhiều ảnh đúng trên cùng truy vấn.

## Tái lập

Dùng [cache sketch](DIRECT_ARRANGEMENT_RESULTS.md) và chạy layout_photo rồi layout_odds qua training-free.ipynb trên A100, 10 worker. Kiểm tra B trên từng photo có sai số cực đại dưới 9e−7. Đảo thứ tự các patch của một photo sau khi ẩn vị trí và đọc riêng cho sai số dưới 1,2e−6. Xem [log Ext-1](patchstudy/layout_photo_1.json) và [Ext-2](patchstudy/layout_photo_2.json). Trên embedding, thêm, bớt, đảo hoặc lặp ảnh và sketch cho sai số điểm dưới 4e−14. Tái lập công thức bằng log tỷ số sau khi nhân cho sai số dưới 4e−14. Đây chưa phải phép kiểm tra lập chỉ mục lại từ ảnh gốc.
