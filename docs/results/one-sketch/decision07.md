# P07 | Kiểm tra thị giác giữa các ảnh đứng cạnh nhau

500 sketch phát triển P04–06. Xét cặp không giao nhau trong top 1.000 của sym. So sánh hoán vị patch với ảnh trắng: +2.1400 cặp sửa ròng/truy vấn, khoảng 95% bootstrap theo lớp [-1.8321, +5.9300]. Không vượt tiêu chí P07; loại diễn giải đặc thù bố cục.

| Tín hiệu | mAP@all | Sửa | Phá | 1–180 | 181–220 | 221–1000 | Sau 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLIP | 29.6425 | 10006 | 10908 | 77 | 8 | -987 | -2797 |
| Z | 76.4887 | 10216 | 10523 | -25 | 11 | -293 | 1049 |
| sym | 77.5643 | 2229 | 2291 | -13 | -4 | -45 | 28 |
| raw | 29.8360 | 9938 | 10960 | 56 | -2 | -1076 | -2918 |
| white | 47.6837 | 10332 | 10538 | 100 | 23 | -329 | -2033 |
| scramble | 56.8292 | 10955 | 10091 | 149 | 15 | 700 | -1598 |
| centroid | 39.4991 | 11174 | 9767 | 76 | 20 | 1311 | 331 |
| noise | 5.2513 | 9717 | 11133 | 5 | -18 | -1403 | -2093 |
| one_null_direction | 56.4528 | 10994 | 10089 | 123 | 14 | 768 | -1815 |
| rand_ref | 23.6046 | 9908 | 11033 | 58 | -5 | -1178 | -2818 |

Sửa và phá đo trong 1.000 vị trí đầu; bốn cột cuối là chênh sửa trừ phá của từng vùng. mAP đo nhánh đứng riêng. Số cặp không phải mAP sau khi kết hợp. Không dùng kết quả này để kết luận về toàn split hoặc chuyển giao.


**Giới hạn của phép so cặp.** Trong top 1.000, đối chiếu `sym` với chính nó đếm 4,520 đảo trên 41,877 cặp khác nhãn. `ranked` xếp theo điểm float32 đã cộng 1, chia 2 và chặn; `swap` so trên điểm thô. Biến đổi đơn điệu này có thể gom điểm thô khác nhau thành đồng hạng. Các cặp trên vì vậy không phải đảo do một cơ chế mới. Không kết luận nguyên nhân từ số sửa/phá tuyệt đối. P07 không vượt đối chứng đã đặt, không chọn ứng viên. Nếu kiểm tra lại, dùng chung thang điểm, tách hòa điểm của mốc, so riêng cặp có thứ tự nghiêm ngặt, kiểm tra `sym` tự đối chiếu phải có 0 đảo. Số liệu đã lưu không đủ khôi phục từng cặp; cần chấm lại trên Kaggle.
