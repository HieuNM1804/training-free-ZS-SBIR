# Có thể khôi phục phần lớn điểm P376 từ hai danh sách 16 tên, nhưng chỉ mục hiện tại chưa đủ nhanh

[Giao thức 8a557c7d](DUAL_LOOKUP_PROTOCOL.md) · [Chỉ mục 58fd1d45](patchstudy/dual_lookup.py) · [Kiểm tra 92529a3a](patchstudy/dual_lookup_check.py) · [Chấm 24110545](patchstudy/dual_lookup_grade.py) · Kiểm tra [1](patchstudy/dual_lookup_check_1.json), [2](patchstudy/dual_lookup_check_2.json) · Điểm [1](patchstudy/dual_lookup_grade_1.json), [2](patchstudy/dual_lookup_grade_2.json)

**Không chọn phiên bản này làm phương pháp chính.** Chấm theo hợp hai danh sách đạt 76,594 / 75,509, hơn P376 +0,151 [−0,095, 0,406] / +0,187 [−0,009, 0,386]. Chênh so FP +7,435 [4,962, 9,931] / +10,817 [6,891, 15,022]. Chỉ mục giảm dung lượng so với lưu phân bố đầy đủ nhưng chậm hơn cả nhân FP16 đầy đủ và đọc 273 từ đơn phương cùng số byte.

## Cách chấm

Mỗi photo lưu vector B 512 chiều fp16, 16 ID trong từ điển (16 bit), xác suất từng ID (fp16) và log Z (fp32). Với 16 tên sketch đề xuất, tính lại xác suất từ B, log Z và từ điển cố định. Với 16 tên photo, đọc xác suất trong q đầy đủ. Mỗi tọa độ nằm trong hợp đóng góp đúng một lần. Với các tên ngoài hợp, nhân tổng xác suất hai phía rồi chia số tên còn lại. Kết quả của phép tính trong double khớp dựng trực tiếp trên 323 cặp mỗi split trong 4,2e−17. Cận Cauchy–Schwarz đối với độ lệch do bù đuôi đúng trên mẫu. Đó là cận điểm từng cặp, không bảo đảm thứ hạng.

| Chấm một bản trừ khi ghi riêng | Byte/photo | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---:|---|---|
| FP |1.024 nếu lưu fp16|69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 đầy đủ fp16 |65.750|76,44 / 82,22 / 7,04 / 74,10|75,32 / 73,29 / 5,29 / 38,08|
| B fp16, tính lại p đầy đủ |1.024|76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,09|
| Hợp hai danh sách, bù đuôi |1.092|76,59 / 82,32 / 7,04 / 72,40|75,51 / 73,44 / 5,20 / 37,25|
| Hợp, không bù |1.092|76,08 / 82,34 / 7,10 / 74,36|75,56 / 73,42 / 5,25 / 37,34|
| Thay 16 ID sketch bằng ngẫu nhiên |1.092|75,14 / 82,52 / 7,10 / 70,61|75,80 / 73,58 / 5,14 / 36,83|
| Giao 16 ID |64|66,15 / 77,09 / 5,19 / 35,38|70,37 / 67,35 / 4,63 / 31,08|
| Top 16 photo |64|74,13 / 82,54 / 7,12 / 73,86|75,86 / 73,55 / 5,17 / 36,85|
| Top 32 photo |128|74,72 / 82,47 / 7,12 / 76,11|75,70 / 73,49 / 5,29 / 37,68|
| Top 256 photo |1.024|75,73 / 82,30 / 7,08 / 77,35|75,42 / 73,31 / 5,33 / 38,16|
| Top 273 photo |1.092|75,75 / 82,30 / 7,07 / 77,44|75,42 / 73,31 / 5,32 / 38,18|
| Top 273 photo chuẩn hóa lại |1.092|76,65 / 81,41 / 7,12 / 72,75|74,70 / 73,18 / 5,25 / 38,15|
| Hai bản, đủ từ double |263.000 nếu lưu đủ|77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|
| Hai bản, hợp và bù |1.092|78,13 / 84,22 / 5,88 / 57,19|78,27 / 76,25 / 4,77 / 33,99|

Trắng là phần trăm truy vấn có 0 ảnh đúng trong 200 kết quả, hạng đầu lấy trung bình. Chênh so top 273 chưa chuẩn hóa là +0,85 [0,40, 1,39] / +0,09 [−0,05, 0,22]. Khi chuẩn hóa lại top 273, còn −0,06 [−0,56, 0,44] / +0,81 [−0,11, 1,74]. [Hai bản](FILL_CHOICE_RESULTS.md) có chênh so hai bản đủ từ +0,27 [−0,01, 0,55] / +0,17 [−0,02, 0,37]. So với [E+A](TAIL_SIDE_RESULTS.md) mức thay đổi dưới 0,002 điểm ở cả hai tập. Không suy ra tác dụng đáng kể của việc dùng khối lượng sau khi biết hợp thay cho khối lượng chỉ theo photo. Chênh điểm từng cặp lớn nhất giữa double và bản lưu gọn là 0,000367 / 0,000322.

## Chi phí một truy vấn

Thời gian CUDA trung vị tính theo mili giây trên A100-SXM4-40GB, 5 lần làm nóng, 50 lượt khác nhau theo cùng chuỗi sketch seed 42, đổi thứ tự giữa phương pháp. Tính từ Q hoặc FP có sẵn, gồm sinh q nếu cần, chưa bao gồm encoder ảnh, đọc đĩa, xếp hạng hay đánh giá. Dùng đúng mã PyTorch, chưa tối ưu kernel. Bộ nhớ là phần lưu theo photo, chưa gồm từ điển fp32 67.328.000 byte, ảnh tạm và checkpoint. Chấm FP trong bảng trên dùng float32, ở đây kiểm tra thời gian fp16.

| Chỉ mục | Ext-1, 17.100 ảnh | Ext-2, 12.552 ảnh |
|---|---:|---:|
| FP fp16 |0,109|0,107|
| Phân bố đầy đủ fp16 |0,998|0,784|
| Phân bố fp16 đổi sang fp32 trước khi chấm |1,749|1,325|
| Lưu B rồi tính lại p theo lô |38,555|28,374|
| Hợp hai phía |1,066|1,030|
| Top 16 photo |0,274|0,262|
| Top 256 photo |0,363|0,301|
| Top 273 photo |0,390|0,318|

## Kiểm tra

Dùng đầu vào [lượt tách đóng góp](TAIL_SIDE_RESULTS.md). Qua training-free.ipynb, PYTHONPATH trỏ vào ab_src, chạy `python -Bu ../patchstudy/dual_lookup_check.py > dual_lookup_check.log` rồi `python -Bu ../patchstudy/dual_lookup_grade.py > dual_lookup_grade.log`. Tái tạo từ pixel, kiểm tra một cặp riêng so với khi thêm, bớt, đảo, nhân bản photo và thay các sketch khác. Có photo cao hơn ở cả 24 cặp. Sai lệch tối đa 5,14e−7 / 3,99e−6, ngưỡng 2e−4. [KD-SBIR](ab_src/tf_sbir/metrics.py) với 6 tiến trình trên [hạng đơn điệu](patchstudy/ranking_depth.py) cho P376, hợp và bù, hai bản đủ, hai bản hợp và bù, top 273 và chuẩn hóa top 273. Lệch dưới 0,000023 điểm phần trăm từng truy vấn. Cấu hình khác tính theo hạng. Bootstrap ghép lớp 10.000 lượt seed 42. Cả hai split đã dùng phát triển, không hiệu chỉnh đa kiểm định, không TU.
