# P112 · Tách đường CLS vào patch tại block 11

**Loại QM.** Với 14.179 sketch riêng lẻ và đủ 17.100 photo Ext-1 trên Kaggle offline, việc giữ tương tác giữa các patch có lợi so với cắt đường CLS. Tuy nhiên dữ liệu không ủng hộ giả thuyết cần biết đúng vị trí nhận thông tin. [Khóa trước](plan.md) · [Điều kiện](gates.json) · Cùng bộ ba (tệp cục bộ).

| Đối chứng | mAP toàn bảng / @200 | QM trừ đối chứng [CI95] | Sửa / hỏng cặp | Đúng vào / ra 200 |
|---|---:|---:|---:|---:|
| CLIP | 30,161 / 42,341 | +39,737 [35,044 · 44,607] | 26.926.053.394 / 3.308.135.797 | 1.433.391 / 444.315 |
| FP | 69,159 / 77,421 | +0,738 [0,277 · 1,209] | 1.152.912.635 / 990.311.685 | 177.445 / 152.918 |
| Qproj | 70,186 / 78,325 | −0,288 [−0,929 · 0,392] | 1.218.699.959 / 1.370.790.448 | 200.639 / 203.876 |
| QT cắt cạnh | 69,244 / 77,906 | +0,654 [0,335 · 0,971] | 630.920.870 / 334.844.667 | 92.735 / 80.919 |
| Sham tráo vị trí | 69,870 / 78,125 | +0,028 [−0,098 · 0,169] | 159.925.937 / 198.882.805 | 44.014 / 40.830 |
| Equal chia đều | 69,885 / 78,128 | +0,013 [−0,115 · 0,159] | 147.985.660 / 190.246.107 | 42.260 / 39.211 |
| QM | 69,897 / 78,246 | | | |

Thay cùng phép tính ở photo PM đạt 67,502, giảm 1,657 [−2,806 · −0,514] so FP. Phía sketch thắng photo 2,395 [1,255 · 3,639]. QM tăng ở 20/25 lớp so FP, 12/25 so Qproj và 9/25 so Sham. Tỷ lệ cặp đúng thay đổi +0,106 [−0,135 · 0,358] điểm so FP. Với các bộ ba gần biên mà FP sai và Qproj sửa, QM so Sham chênh −0,096 [−1,903 · 2,119] điểm phần trăm. Trên nhóm đối chứng cùng sai chênh +0,050 [−0,890 · 0,962]. Chưa chỉ ra lợi thế của đúng vị trí. Không chuyển Ext-2 hoặc TU. Không cộng QM vào Qproj.

## Điều rút ra sau phép thử

Cắt toàn bộ đường đọc làm mất cả hai tác động. So FP, chỉ giữ tương tác patch tăng 0,738 điểm, chỉ giữ nội dung từ CLS giảm 0,380, cắt cả hai tăng 0,085 [−0,489 · 0,653]. Ở 2201 sketch, QT giảm AP trong khi QM tăng. Đảo lại có 494 sketch. So với FP, QM và Qproj cùng làm hại 2571 sketch. Dấu từng nhóm (tệp cục bộ). Có 7.012 sketch tăng AP khi giữ nguyên hạng đúng đầu tiên, chỉ 0,00109 trong 0,73840 điểm đến từ ảnh đúng đầu tiên.

Mã 6d30daa5 trong experiments/visual_cls_relay, chạy test_identity.py rồi launch.py --start, pull.py --watch và finish.py từ thư mục gốc trong phiên sạch. Gói (tệp cục bộ) · [Kiểm tra](validation.json) · Đối chiếu từng phần (tệp cục bộ) · [Kết quả](metrics.csv) · [Đổi hạng](paired.json). Khởi động và dựng chỉ mục 73,8–88,2 giây, đỉnh 1,73 GB, trung vị 21,9–22,1 ms cho worker chung 16 cấu hình. Hai T4 đều khớp điểm theo ID. Probe 3-0 của Both tráo hai vị trí hòa ngoài 200. CI95 ghép 25 lớp với 10.000 lượt seed 42. Đây là phân tích trên tập phát triển.

## Những lỗi còn nguyên sau ba cách đọc

Phân tích hậu nghiệm chỉ dùng kết quả chấm. Gọi A và B là tập cặp đúng–sai đổi thứ tự khi chuyển FP sang Qproj và QM. H là khoảng cách Hamming giữa hai thứ tự nhị phân trên các cặp. Có |A ∩ B| = (|A| + |B| − H)/2. Số sửa trùng ít nhất bằng giao này trừ số hỏng nhỏ hơn và không âm. Từ đó chặn dưới số lỗi chung theo từng sketch, trừ riêng bất định do hòa. Kiểm tra trên 256 tổ hợp các mẫu dấu. Cận (tệp cục bộ) cho 7.972.583.166 đến 8.308.600.004 cặp cùng sai, tương ứng 80,37–83,76% số lỗi FP theo KD. CI95 bootstrap lớp của ước lượng cận dưới là [77,58 · 82,83]. Đây là hai cận từ sổ đếm, không phải khoảng tin cậy của tỷ lệ thực.

Với R ảnh đúng và một ảnh đúng xếp hạng r, mỗi ảnh sai đứng trước nó đóng góp 1/(Rr) vào mất AP. Trong 30,103 điểm mất của QM, 26,311 là lỗi nghiêm ngặt cùng FP, 18,534 trong đó có ảnh đúng ở sau 1.000 theo QM. Lỗi mới 3,791 và phần hòa dưới 0,0001. Chỉ hai cách đọc có sổ mất AP (tệp cục bộ) trong phép so này. Không gán 26,311 cho cả ba.

Nếu biết nhãn để chọn trọn một bảng trong FP, QM, Qproj cho mỗi sketch, cận trên (tệp cục bộ) đạt 71,208. Tăng 1,022 [0,686 · 1,474] so Qproj. Đây chỉ là kiểm tra sau chấm. Mã ceiling.py, common.py và audit_loss.py tại 69bf6164. Bước kế tiếp cần đo trực tiếp mất AP cùng sai của cả ba ở cùng bộ ba trước khi quy nguyên nhân cho tầng sớm hơn.
