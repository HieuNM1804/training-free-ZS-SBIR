# Mức tăng nhỏ vì các sketch tăng và giảm bù trừ nhau

[Giao thức 4d905cbe](FILL_BALANCE_PROTOCOL.md) · [Mã eee00971](patchstudy/fill_balance.py) · [Kết quả Ext-1](patchstudy/fill_balance_1.json) · [Kết quả Ext-2](patchstudy/fill_balance_2.json) · [Sáu hàng gốc](FP_FILL_AUDIT_RESULTS.md)

**Dừng chọn giữa FP gốc và FP tô giữ khoảng rỗng.** Trên đúng 14.179 sketch Ext-1, nếu biết trước AP để luôn chọn bản tốt hơn, điểm cũng chỉ đạt 73,303. Cần 74,159 để tăng 5 so với FP. Giới hạn này chỉ đúng cho việc chọn một trong hai bảng xếp hạng đã có của mỗi sketch. Nó không áp dụng cho cách chấm mới hay ghép điểm.

## Đã thay gì?

Mực và photo giữ nguyên. Chỉ làm tối pixel trắng tuyệt đối, dựa vào [mức bị bao quanh](patchstudy/fp_fill_check.py) và [tỷ lệ tia cắt số đoạn mực lẻ trong tám hướng](patchstudy/negative_space_encode.py). Ví dụ, một tia từ giữa lỗ tay cầm kéo có thể cắt hai đường biên trước khi ra nền. Phép đếm chỉ là xấp xỉ vì nét có thể hở, chạm nhau và chứa chi tiết. [Đối chứng tráo](patchstudy/fp_fill_encode.py) giữ nguyên các mức xám trong phần được phép tô của từng patch 32 × 32 và tráo vị trí. Đối chứng vẫn biết phần nào có thể tô.

G và L là tổng tăng và tổng giảm AP, mỗi tổng chia cho toàn bộ số truy vấn. Tăng ròng bằng G − L trước làm tròn. Cột trần dùng nhãn sau đánh giá. Trắng là không có ảnh đúng trong 200 kết quả đầu. Dùng mAP@all trên Ext-1, mAP@200 trên Ext-2.

| Hàng | G | L | Ròng [95%] | Trần | Số tăng / giảm ≥5 AP | Hết trắng / mới trắng |
|---|---:|---:|---|---:|---:|---:|
|FP Ext-1|4,144|3,737|+0,41 [−1,08, 2,14]|73,303|2611 / 2397|180 / 131|
|P376 Ext-1|4,038|3,665|+0,37 [−1,37, 2,62]|80,481|2182 / 2229|389 / 272|
|FP Ext-2|6,491|4,034|+2,46 [−0,23, 5,28]|71,182|3280 / 2421|140 / 134|
|P376 Ext-2|6,485|4,425|+2,06 [−0,46, 4,71]|81,808|2440 / 1752|284 / 264|

Với FP Ext-1, 2.611 sketch tăng ít nhất 5 điểm AP nhưng 2.397 giảm ít nhất 5. [Theo lớp](patchstudy/fp_fill_audit_1.json), cá đuối tăng 15,18 còn cốc giảm 4,49. Ngay trong một lớp cũng có cả hai chiều. Ở Ext-2, hết trắng 140 và mới trắng 134, chỉ bớt sáu truy vấn trắng dù mAP tăng 2,46.

## Cùng một lớp có thể phản ứng trái chiều

Mỗi truy vấn có thay đổi d. Gọi A là trung bình |d|, C là trung bình trị tuyệt đối của thay đổi trung bình từng lớp, có trọng số số truy vấn. Phần tăng bị bù trừ trong lớp bằng (A − C)/2, phần bị bù trừ giữa lớp bằng (C − |G − L|)/2. Tổng bằng min(G,L). Đây là phân rã đại số trên mẫu.

| Hàng | A | Trong lớp | Giữa lớp | Trung vị trị tuyệt đối | Lớp tăng |
|---|---:|---:|---:|---:|---:|
|FP Ext-1|7,881|2,395|1,342|2,224|11|
|P376 Ext-1|7,703|2,137|1,528|1,514|12|
|FP Ext-2|10,525|2,709|1,325|3,744|11|
|P376 Ext-2|10,910|2,991|1,433|0,876|13|

## Tráo vị trí mà vẫn giữ lượng xám

Hai cột đầu là phần lợi và hại cùng xuất hiện trên cùng một truy vấn, lấy giá trị nhỏ hơn theo từng chiều rồi trung bình. Khoảng 77–79% phần lợi G của FP cũng có khi tráo. Mức chênh riêng giữa hai cách đặt xám có khoảng tin cậy chứa 0 ở cả bốn hàng.

| Hàng | Lợi trùng | Hại trùng | Tráo trừ gốc | Giữ khoảng rỗng trừ tráo |
|---|---:|---:|---|---|
|FP Ext-1|3,197|2,570|+0,36 [−1,36, 2,32]|+0,05 [−0,62, 0,74]|
|P376 Ext-1|3,117|2,552|+0,14 [−1,71, 2,59]|+0,23 [−0,43, 0,97]|
|FP Ext-2|5,156|2,832|+2,06 [−0,98, 5,14]|+0,40 [−0,66, 1,62]|
|P376 Ext-2|5,124|2,813|+2,27 [−0,53, 5,22]|−0,21 [−1,45, 0,90]|

Kết quả phù hợp với việc phần lớn lợi ích còn lại khi giữ lượng xám trong vùng, chưa xác định CLIP dùng cơ chế nào. Tráo chỉ dùng một seed. [Hai bản của P376](SKETCH_CLOSURE_RESULTS.md) dùng quy tắc tô khác, không suy ra trần cho cách đó. Không lấy chênh sẵn có giữa P376 và FP làm lợi ích của tô.

## Kiểm chứng

| Hàng | Ext-1 mAP / P@100 / trắng % / hạng đầu TB | Ext-2 mAP / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,691 / 61,531 / 2,600 / 21,009|
|FP giữ khoảng rỗng|69,566 / 77,370 / 3,167 / 30,480|67,148 / 63,784 / 2,552 / 20,681|
|FP tráo|69,519 / 77,576 / 3,216 / 31,169|66,750 / 63,339 / 2,529 / 20,819|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 giữ khoảng rỗng|76,815 / 82,939 / 6,206 / 58,456|77,383 / 75,504 / 5,128 / 36,515|
|P376 tráo|76,582 / 82,847 / 6,369 / 60,230|77,588 / 75,496 / 4,994 / 35,907|

Chạy fill_balance.py từ cùng thư mục đầu ra sau fp_fill_audit.py qua training-free.ipynb trên A100 40 GB. SHA-256 đầu vào khớp lần chạy kiểm tra độc lập từ pixel. Cả sáu hàng khớp đúng các trung bình đã lưu, chấm lại KD-SBIR bằng sáu worker, sai khác tối đa dưới 0,000020 điểm trên từng sketch. Giữ bản trùng, phá hòa seed 42, bootstrap ghép 10.000 lần theo lớp seed 42. Hai split dùng để phát triển. Không thử TU-Berlin.
