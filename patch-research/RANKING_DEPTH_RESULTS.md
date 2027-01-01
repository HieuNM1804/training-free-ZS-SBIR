# Thu hẹp từ điển làm mất ưu thế ở 100 ảnh đúng đầu tiên

[Giao thức e16ca0dc](RANKING_DEPTH_PROTOCOL.md) · [Mã 24e860db](patchstudy/ranking_depth.py) · [Ext-1](patchstudy/ranking_depth_1.json) · [Ext-2](patchstudy/ranking_depth_2.json)

**Khi thay P376 bằng C, mức thay đổi ở các ảnh đúng sau ảnh đúng thứ 100 cao hơn phần đầu 5,09 [2,81, 7,30] / 5,86 [3,66, 7,79] điểm.** Xu hướng có ở 23/25 và 19/21 lớp. Đây là chênh lệch giữa hai hiệu ứng. Khoảng bootstrap cho mức tăng riêng ở phần sau vẫn chứa 0.

Với R ảnh đúng, rᵢ là hạng ảnh đúng thứ i. Tính precision i/rᵢ cho mọi i, lấy trung bình riêng 100 ảnh đúng đầu và R−100 ảnh đúng sau, rồi lấy trung bình theo sketch. Thứ tự ảnh đúng thay đổi giữa hai cách chấm. Mỗi ô là chênh C trừ P376, đơn vị điểm phần trăm. Chỉ tách nhóm sau chấm, giữ nguyên mọi ứng viên.

| Nhóm | Số lớp | Đầu | Sau | Sau trừ đầu, CI 95% |
|---|---:|---:|---:|---:|
| Ext-1 toàn tập | 25 | −2,77 | +2,32 | +5,09 [2,81, 7,30] |
| Ext-1 giữ tên trong C | 20 | −1,69 | +4,90 | +6,58 [4,89, 8,63] |
| Ext-1 bỏ bốn lớp chung | 21 | −1,33 | +4,18 | +5,50 [3,30, 7,79] |
| Ext-2 toàn tập | 21 | −4,90 | +0,96 | +5,86 [3,66, 7,79] |
| Ext-2 giữ tên trong C | 16 | −3,89 | +3,38 | +7,26 [5,73, 8,93] |
| Ext-2 bỏ bốn lớp chung | 17 | −3,94 | +2,64 | +6,59 [4,67, 8,46] |

Ở tất cả 20 / 16 lớp có tên trong C, thay đổi ở phần sau cao hơn phần đầu. Mức thay đổi riêng ở phần đầu toàn tập là −2,77 [−5,60, −0,93] / −4,90 [−9,36, −0,38]. Phần sau +2,32 [−2,18, +5,59] / +0,96 [−4,47, +5,71]. Không đủ để tuyên bố tăng đồng đều ở phần sau.

## Điểm theo hai phạm vi đánh giá

| Tập và cách chấm | mAP@all | mAP@200 | P@100 | P@200 | Trắng 200 (%) | Hạng đầu |
|---|---:|---:|---:|---:|---:|---:|
| Ext-1 FP | 69,16 | 77,42 | 76,85 | 75,92 | 3,51 | 38,05 |
| Ext-1 P376 | 76,44 | 82,75 | 82,22 | 81,84 | 7,03 | 74,09 |
| Ext-1 U | 72,35 | 80,67 | 79,62 | 78,63 | 8,88 | 94,11 |
| Ext-1 C | 78,02 | 80,78 | 79,99 | 80,24 | 7,82 | 79,70 |
| Ext-1 chỉ D | 70,40 | 76,59 | 76,00 | 75,76 | 7,00 | 74,22 |
| Ext-2 FP | 56,29 | 64,69 | 63,38 | 61,53 | 2,60 | 21,01 |
| Ext-2 P376 | 68,15 | 75,32 | 74,49 | 73,29 | 5,29 | 38,08 |
| Ext-2 U | 61,41 | 68,35 | 66,96 | 65,62 | 8,67 | 69,09 |
| Ext-2 C | 68,06 | 71,24 | 70,12 | 69,93 | 6,23 | 49,49 |
| Ext-2 chỉ D | 64,50 | 72,27 | 71,37 | 70,06 | 5,07 | 37,09 |

U là phần khớp bằng các từ của C trong phân bố gốc. C và D chuẩn hóa lại từng phần như [trước](CORE_COMPETITION_RESULTS.md). Mốc chính giữ mAP@all cho Ext-1, mAP@200 cho Ext-2. Chênh C trừ P376 khi dùng @all cao hơn @200 là 3,55 [1,67, 5,41] / 3,99 [2,21, 5,51]. Với S là tổng precision tại vị trí đúng thuộc 200 kết quả đầu, thay S/h theo KD bằng S/200 khi đo hiệu ứng, thay đổi −0,05 [−1,21, +0,81] / +0,50 [−0,96, +1,85]. Khác biệt mẫu số trong 200 vị trí chưa đủ giải thích hiệu ứng.

## Kiểm chứng

Chạy training-free.ipynb trên A100, 10 worker, bootstrap ghép lớp 10.000 lần seed 42. Kiểm từng sketch của P376 và C bằng hàm gốc metric_batches trên mọi xếp hạng của cả hai split, cả hai phạm vi chấm. Mã hóa thứ hạng đơn điệu duy nhất sau phá hòa. Sai lệch cực đại dưới 0,000020 điểm AP hoặc precision. Hai cách phân rã từng AP@all khớp trong 1e−9. Không dùng thứ tự hit hay nhãn trong hàm điểm. Hai split đã được dùng phát triển.

Trong JSON thứ tự cột là AP@all, AP@200, P@100, P@200, trắng 200, hạng đầu, S/R, T/R, precision trung bình của 100 hit đầu, các hit còn lại, S/200, số hit trong 200, đóng góp 100 hit đầu vào AP@all và đóng góp của các hit còn lại. T là tổng precision tại các hit sau vị trí 200. Cần đo tiếp sự thay đổi trên cùng từng cặp ảnh để phân biệt đổi vị trí với đổi thành phần ảnh.
