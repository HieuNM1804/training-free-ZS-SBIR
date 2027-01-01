# Một đề xuất tên từ photo tăng ở hạng sâu, chưa có lợi thế trước đối chứng cùng khối lượng

[Thiết kế 603c0332](OPTIONAL_NAMES_PROTOCOL.md) · [Mã 662c3530](patchstudy/optional_names.py) · [Ext-1](patchstudy/optional_names_1.json) · [Ext-2](patchstudy/optional_names_2.json)

**Loại cơ chế chọn một tên ngoài danh sách theo phép thử này.** So FP, mức tăng +10,30 [7,56, 13,20] / +8,97 [3,87, 14,18] điểm. So P376, chênh +3,01 [1,46, 4,67] / −1,66 [−4,36, 1,70]. Đối chứng giữ tổng khối lượng ngoài C rồi chia theo bình phương xác suất gốc đạt gần như bằng nhau, chênh phương pháp trừ đối chứng chỉ +0,020 [−0,007, +0,058] / −0,046 [−0,171, +0,038]. Bootstrap lớp 10.000 lần seed 42, khoảng 95% trên hai tập phát triển.

| Điểm | Ext-1 mAP / P@100 / trắng / hạng đầu | Ext-2 mAP / P@200 / trắng / hạng đầu |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| P376 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| Chỉ C | 78,02 / 79,99 / 7,82 / 79,70 | 71,24 / 69,93 / 6,23 / 49,49 |
| Đề xuất từ sketch | 73,94 / 80,65 / 8,63 / 92,58 | 71,11 / 68,75 / 7,89 / 61,10 |
| Photo, C ngẫu nhiên | 73,11 / 81,29 / 6,72 / 61,89 | 73,28 / 70,34 / 5,28 / 40,26 |
| Photo, luôn giữ tên ngoài cao nhất | 77,67 / 80,57 / 6,05 / 55,49 | 73,66 / 71,64 / 4,48 / 30,80 |
| Cùng tổng xác suất ngoài C, chia theo p | 79,15 / 80,85 / 7,41 / 74,79 | 72,89 / 71,66 / 5,86 / 45,52 |
| Cùng tổng xác suất ngoài C, chia theo p² | 79,44 / 81,06 / 7,36 / 74,21 | 73,70 / 72,47 / 5,80 / 43,51 |
| Đề xuất từ photo theo p | 79,46 / 81,06 / 7,40 / 74,61 | 73,66 / 72,47 / 5,83 / 44,21 |

## Ảnh đúng sớm và muộn

Khối lượng ngoài C của photo sau biến đổi có trung vị 5,8% / 6,6%. So P376, precision tại 100 ảnh đúng đầu giảm 1,71 / 2,45 điểm, phần sau tăng 3,85 / 3,06. Nếu chỉ để chẩn đoán mà tính @all cho Ext-2, chênh +2,09 [−0,81, +5,19]. Với @200 trên Ext-1, chênh −0,97 [−1,88, −0,09]. Thước đo chính giữ nguyên. Kiểu thay đổi này phù hợp [kết quả phân rã trước](RANKING_DEPTH_RESULTS.md). Phương pháp vượt mốc số hit ở 7/217 và 7/161 truy vấn [nhóm A](CONFLICT_BOUNDS_RESULTS.md), 34/51 và 58/91 ở nhóm B.

## Kiểm chứng

Qua training-free.ipynb trên A100. Ở lần chạy 76b94665, đếm số ảnh đúng sau chuyển đổi đơn vị phần trăm gây sai số dấu phẩy động khi xét ngưỡng nghiêm ngặt. Quy mô nhóm A là 219 / 163 thay vì 217 / 161. Bản 662c3530 kiểm tra sai số dưới 1e−9 rồi khôi phục số nguyên trước khi so. Chạy lại toàn phần, bốn cột chỉ số chính và mọi hiệu ứng độ sâu khớp chính xác trên cả hai split, quy mô nhóm A và B đúng. Kiểm tra tổng xác suất, so công thức rút gọn với kỳ vọng tường minh trên 8 × 11 cặp, thêm, bớt, đảo và nhân bản ở mức đặc trưng cho sai số dưới 1e−13.

Chỉ số ở đây theo hàm thứ hạng đã đối chiếu với KD trên P376 và C trong [lần xác minh](RANKING_DEPTH_RESULTS.md). Chưa tái kiểm phương pháp bị loại từ RGB hoặc dùng TU-Berlin. Không dùng kết quả này để kết luận đạt mục tiêu.
