# P434 · Hướng thị giác từ trọng số của DD

Loại theo [kế hoạch](plan.md). Mẫu P350, CLIP ViT-B/32, 32.875 từ, β=90 và dot. Giữ đủ photo. CI 95% bootstrap ghép cặp theo lớp với 10.000 lần, seed 42.

|Kết quả|Ext-1 @all, 1.000|Ext-2 @200, 840|
|---|---:|---:|
|DD|76,423|74,508|
|Bỏ hướng u|76,669|73,263|
|Chênh và CI 95%|+0,246 [−0,743, 1,265]|−1,246 [−4,466, 1,292]|
|Bỏ hướng u, không chuẩn hóa|76,555|73,513|
|Bỏ tâm từ điển|77,003|71,446|
|Không mã vị trí trong u|76,409|72,900|
|Tráo kênh u|76,445|74,620|

Cosine trung vị giữa x và u là 0,356 / 0,362. Đối chứng đồng nhất có sai lệch AP tối đa 0,0049 / 0,0085 điểm. DD chính trùng từng AP với P350. Trong nhóm trượt 32 ở cả bốn cách đọc, mức tăng nội nhóm +1,206 / +0,714 chỉ đóng góp +0,269 / +0,211 điểm vào trung bình mẫu. Các nhóm khác cộng lại −0,022 / −1,457. Xem [phân rã](account.csv).

Hậu kiểm mở rộng trên 16 cặp liền hạng trong top32 mỗi sketch của P301. Với từng lớp và cặp hạng lấy một nửa chênh giữa hai hướng sắp theo mức ưu tiên của u về lợi thế AP từ hạng trên trừ dưới. AP từ đơn dùng trung bình hai nửa P302. Dấu dương ủng hộ từ có ưu tiên thấp. Với nhóm khó 3.253 / 3.910 sketch, ước lượng −0,155 [−0,870, 0,501] / +1,094 [−0,443, 2,357]. Không cố định chính xác logit DD, không suy ra quan hệ nhân quả. Nhãn chỉ dùng hậu kiểm. [Bảng cặp](rank_pairs.csv).

Tái lập theo thứ tự launch.py, fetch.py, report.py, account.py, pairs.py trong môi trường P428 với P301, P302, P350, P351, P376 và P426. [Điểm](scores.csv), [đối chứng](vs.csv).
