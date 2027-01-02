# Với cùng số tên, FP toàn hình giữ được nhiều cơ hội hơn hợp của các patch

[Đăng ký 42f078fe](PATCH_CEILING_PROTOCOL.md) · [Mã 2c13a68a](patchstudy/patch_ceiling.py) · [Ext-1](patchstudy/patch_ceiling_1.json) · [Ext-2](patchstudy/patch_ceiling_2.json)

**Dừng dùng hợp patch để lập danh sách tên thay thế.** Hậu kiểm biết tên lớp thật trong danh sách, lợi thế của hợp patch so với Q toàn hình là +1,73 / +2,76 điểm. Với đối chứng FP toàn hình cùng số từ, lợi thế đổi thành −0,47 [−0,89, −0,16] / −0,92 [−2,00, −0,12]. Trong số tên thật tìm được ở hợp patch, FP cũng giữ được 2.427/2.571 và 2.839/3.005, lần lượt 94,4% và 94,5%. Phần lợi chỉ xuất hiện trong danh sách patch so FP là 0,28 / 0,39 điểm mAP toàn tập. Phép thử không loại trừ thông tin khác như quan hệ giữa các vị trí.

## Diễn giải

Giữ P376 với sketch Q, photo B, từ điển 32.875, hệ số 90. Yếu nghĩa là đứng sau 32 trên Q. Lấy hợp 32 tên của từng ô mực, loại tên mạnh trên Q, rồi chọn đúng cùng số lượng từ yếu theo Q hoặc FP toàn hình. Q và FP dùng cùng ảnh và văn bản. FP ở đây là nguồn xếp tên, không thay điểm gốc bằng cosine FP. Các điều kiện trùng vị trí theo [phép xóa](LOCATION_TEST_RESULTS.md). Chỉ sau khi đóng băng tập tên, biết nhãn để kiểm tra xem danh sách có chứa tên đích không. Nếu có, khi một photo có tên đích trong 32 từ đầu thì nâng hạng tử đó lên mức hạng 32 phía sketch, kể cả với photo sai. Không cộng thêm các tên khác.

**Toàn bộ số liệu sau là phép đo dùng nhãn**, ngoại trừ ba mốc FP, P376 và hai bản. Trần ở đây chỉ cho phép chọn giữa giữ gốc và tăng đúng tên như mô tả. Không dùng để nhận đạt goal. Các mức 79–82 không phải mAP của một thuật toán nhận dạng tên.

| Miền được chọn | Ext-1 số tên TB / số tìm thấy / mAP / trần | Ext-2 số tên TB / số tìm thấy / mAP / trần |
|---|---|---|
|Mọi tên ngoài 32|32843,00 / 3887 / 81,20 / 81,20|32843,00 / 4451 / 82,63 / 82,70|
|Hợp các ô có mực|235,86 / 2571 / 79,00 / 79,00|230,37 / 3005 / 79,15 / 79,19|
|Q, số tên bằng hợp|235,86 / 1894 / 77,27 / 77,27|230,37 / 1975 / 76,39 / 76,40|
|FP, số tên bằng hợp|235,86 / 2931 / 79,47 / 79,47|230,37 / 3433 / 80,07 / 80,12|
|Trùng vị trí|33,50 / 409 / 76,84 / 76,84|32,70 / 488 / 75,90 / 75,91|
|Q, bằng số trùng vị trí|33,50 / 772 / 76,56 / 76,56|32,70 / 723 / 75,44 / 75,44|
|Từ ô chứng kiến theo Q, bằng số trùng vị trí|33,50 / 1464 / 77,13 / 77,13|32,70 / 1562 / 76,19 / 76,20|

Tổng số sketch có tên trong từ vựng nhưng nằm sau hạng 32 là 3.887 / 4.451. Mọi thay đổi dưới đây đều chia cho toàn bộ 14.179 / 12.694 sketch.

| Miền được chọn | Ext-1 ΔmAP [95%] / từ hạng 33–512 / sau 512 | Ext-2 ΔmAP [95%] / từ hạng 33–512 / sau 512 |
|---|---|---|
|Mọi tên ngoài 32|+4,76 [3,04, 6,82] / 1,25 / 3,50|+7,31 [4,04, 10,97] / 1,68 / 5,63|
|Hợp các ô có mực|+2,55 [1,52, 3,76] / 1,07 / 1,49|+3,83 [1,78, 6,19] / 1,35 / 2,48|
|Q, số tên bằng hợp|+0,82 [0,54, 1,14] / 0,82 / 0,00|+1,07 [0,61, 1,64] / 1,07 / 0,00|
|FP, số tên bằng hợp|+3,03 [1,75, 4,48] / 1,19 / 1,84|+4,75 [1,97, 7,94] / 1,54 / 3,22|
|Trùng vị trí|+0,40 [0,22, 0,60] / 0,19 / 0,21|+0,58 [0,27, 0,95] / 0,23 / 0,35|
|Q, bằng số trùng vị trí|+0,12 [0,08, 0,17] / 0,12 / 0,00|+0,12 [0,07, 0,17] / 0,12 / 0,00|
|Từ ô chứng kiến theo Q, bằng số trùng vị trí|+0,68 [0,42, 0,99] / 0,61 / 0,07|+0,87 [0,43, 1,40] / 0,76 / 0,11|

| Hai miền A và B | Số chỉ A / chỉ B / chung | Lợi chỉ A / chỉ B / chung | Δ A − B [95%] |
|---|---|---|---|
|Hợp các ô có mực và Q, số tên bằng hợp Ext-1|902 / 225 / 1669|1,831 / 0,100 / 0,724|+1,73 [0,96, 2,66]|
|Hợp các ô có mực và Q, số tên bằng hợp Ext-2|1176 / 146 / 1829|2,873 / 0,113 / 0,955|+2,76 [1,06, 4,73]|
|Hợp các ô có mực và FP, số tên bằng hợp Ext-1|144 / 504 / 2427|0,276 / 0,748 / 2,279|−0,47 [−0,89, −0,16]|
|Hợp các ô có mực và FP, số tên bằng hợp Ext-2|166 / 594 / 2839|0,391 / 1,315 / 3,437|−0,92 [−2,00, −0,12]|
|Trùng vị trí và Từ ô chứng kiến theo Q, bằng số trùng vị trí Ext-1|133 / 1188 / 276|0,253 / 0,540 / 0,145|−0,29 [−0,47, −0,14]|
|Trùng vị trí và Từ ô chứng kiến theo Q, bằng số trùng vị trí Ext-2|199 / 1273 / 289|0,389 / 0,682 / 0,190|−0,29 [−0,64, −0,02]|
|Trùng vị trí và Q, bằng số trùng vị trí Ext-1|292 / 655 / 117|0,377 / 0,101 / 0,020|+0,28 [0,14, 0,44]|
|Trùng vị trí và Q, bằng số trùng vị trí Ext-2|378 / 613 / 110|0,558 / 0,096 / 0,021|+0,46 [0,19, 0,80]|

Không nên dùng số tên đúng khớp riêng làm đại diện cho AP. Ví dụ trùng vị trí tìm được ít tên đúng hơn Q ngắn, nhưng lợi thế nằm ở tên sau hạng 512. Dù biết đáp án ở mọi tên đủ điều kiện, trùng vị trí vẫn chỉ đổi +0,40 / +0,58 mAP. So với FP toàn hình, hợp patch hầu như chỉ tăng cơ hội đã có. Câu hỏi còn mở là có thể tách được từ nào do FP đưa lên khỏi những từ sai cũng được FP ưu tiên hay không. Cần đánh giá trước chi phí đề xuất sai.

## Đối chiếu KD-SBIR

| Hàng, từ hàng 4 dùng nhãn | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP cosine|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Hai bản|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Mọi tên ngoài 32|81,200 / 89,265 / 2,631 / 16,380|82,634 / 80,888 / 1,796 / 13,201|
|Hợp các ô có mực|78,997 / 86,188 / 5,219 / 57,907|79,151 / 77,305 / 3,978 / 29,118|
|Q, số tên bằng hợp|77,266 / 83,505 / 6,658 / 71,904|76,391 / 74,315 / 5,058 / 36,564|
|FP, số tên bằng hợp|79,469 / 86,891 / 4,880 / 56,251|80,075 / 78,371 / 3,789 / 27,989|
|Trùng vị trí|76,839 / 82,845 / 6,749 / 71,115|75,901 / 73,881 / 5,065 / 36,581|
|Q, bằng số trùng vị trí|76,564 / 82,397 / 6,975 / 73,861|75,439 / 73,390 / 5,254 / 37,945|
|Từ ô chứng kiến theo Q, bằng số trùng vị trí|77,127 / 83,282 / 6,806 / 72,442|76,194 / 74,151 / 5,136 / 37,273|

Chạy patch_ceiling.py sau location_grade.py và proposal_grade.py qua training-free.ipynb trên A100. Hậu kiểm không tạo công thức điểm độc lập mới. Kiểm tra đúng số từ từng sketch, khớp số tên tìm thấy của mỗi nhóm hạng cũ và [điểm mọi tên](PROPOSAL_BOUNDS_RESULTS.md). Tạo thứ hạng từ hai đầu mút, so lại xếp hạng trực tiếp trên lô đầu. KD-SBIR 9 worker trên cả 10 hàng, độ lệch từng sketch dưới 0,000020 điểm. Phá hòa và bootstrap ghép lớp 10.000 lượt seed 42. Dùng mọi ảnh gồm cả bản trùng. Chưa hiệu chỉnh nhiều phép, cả hai split dùng phát triển. Không mở TU-Berlin.
