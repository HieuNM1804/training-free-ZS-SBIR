# CLIP vẫn xếp sai khi cả ba ảnh đều phân biệt được hai tên lớp

[Thiết kế 38bb353f](ERROR_TRIAD_PROTOCOL.md) · [Mã dfd76733](patchstudy/error_triad.py) · [Ext-1](patchstudy/error_triad_1.json) · [Ext-2](patchstudy/error_triad_2.json)

**Ưu tiên kiểm tra phép đối sánh.** Khi tính toàn bộ thứ hạng, lỗi có cả ba ảnh phân biệt đúng hai tên chiếm 13,26 / 14,17 điểm mAP của P376. Nhóm này lớn hơn nhóm chỉ sketch chọn sai 6,67 [4,24, 9,57] / 7,34 [2,55, 12,86] điểm. Ở mốc chính Ext-2 @200 hai nhóm sát nhau, chênh 0,59 [−1,46, 2,79], và các truy vấn trắng chiếm riêng 5,29 điểm. Chưa đủ để nói cơ chế chỉ sửa nhóm đầu sẽ thắng trên cả hai mốc. Số điểm bên dưới là phân bổ mất mát, không phải dự báo mức tăng.

## Cách đọc

Với một ảnh đúng ở hạng r và một ảnh sai đứng trước, trọng số cặp là 100/(rH), H là số ảnh đúng dùng làm mẫu số AP của sketch. Cặp chỉ được xét sau khi đóng băng toàn bộ xếp hạng. Mỗi ảnh được hỏi đúng hai tên, tên lớp sketch và tên lớp của ảnh sai. 111 nghĩa là sketch và hai photo đều thích tên đúng của riêng mình. 011 nghĩa là chỉ sketch chọn sai. Cột photo gom sáu trường hợp ít nhất một photo chọn sai, kể cả khi sketch cũng sai. Không tách thêm trường hợp hòa vì không ghi nhận khối lượng hòa. Cột thiếu tên cho cặp thiếu ít nhất một ID đơn. Cột trắng tính trọn 100 điểm mất khi H=0. Mọi cột đóng góp trên toàn tập, đơn vị điểm mAP.

FP xếp bằng cosine nhưng dùng cùng đầu đọc Q và B để phân loại lỗi. Hai bản dùng P376 trên sketch gốc và tô, với quyết định sketch lấy theo trung bình hai phân bố. Dòng S cố định giữ thứ hạng hai bản, dùng Q của bản gốc lúc phân loại lỗi. Cùng vị trí xếp hạng có thể mang nhãn nhóm khác.

### Ext-1

| Phép đo | 111 | 011 | Photo | Thiếu tên | Trắng | Tổng |
|---|---:|---:|---:|---:|---:|---:|
|@all FP|20,72|5,21|1,47|3,44|0,00|30,84|
|@all P376|13,26|6,59|0,97|2,74|0,00|23,56|
|@all Hai bản|12,86|5,90|0,96|2,42|0,00|22,14|
|@all Hai bản, S theo sketch gốc|12,60|6,16|0,96|2,42|0,00|22,14|
|@200 FP|10,29|4,82|1,61|2,35|3,51|22,58|
|@200 P376|4,52|3,91|0,60|1,19|7,03|17,25|
|@200 Hai bản|4,17|3,73|0,58|1,03|5,92|15,42|
|@200 Hai bản, S theo sketch gốc|4,23|3,66|0,58|1,03|5,92|15,42|

### Ext-2

| Phép đo | 111 | 011 | Photo | Thiếu tên | Trắng | Tổng |
|---|---:|---:|---:|---:|---:|---:|
|@all FP|23,73|5,69|3,06|11,22|0,00|43,71|
|@all P376|14,17|6,83|2,23|8,62|0,00|31,85|
|@all Hai bản|13,43|5,68|2,18|8,33|0,00|29,62|
|@all Hai bản, S theo sketch gốc|12,90|6,20|2,18|8,33|0,00|29,62|
|@200 FP|15,51|6,70|3,10|7,40|2,60|35,31|
|@200 P376|6,90|6,31|1,49|4,69|5,29|24,68|
|@200 Hai bản|6,03|5,14|1,36|4,49|4,88|21,90|
|@200 Hai bản, S theo sketch gốc|5,74|5,44|1,36|4,49|4,88|21,90|

## Tại hai độ sâu chính

| Mất mAP P376 | Ext-1 @all [95%] | Ext-2 @200 [95%] |
|---|---|---|
|Cả ba đúng|13,26 [10,44, 16,36]|6,90 [4,26, 10,25]|
|Chỉ sketch sai|6,59 [4,82, 8,56]|6,31 [3,64, 9,35]|
|Ít nhất một photo sai|0,97 [0,58, 1,48]|1,49 [0,76, 2,34]|
|Thiếu tên|2,74 [1,66, 3,98]|4,69 [1,80, 8,46]|
|Trắng|0,00 [0,00, 0,00]|5,29 [3,45, 7,28]|

P376 có 56,27% / 27,97% **phần thiếu so với 100** rơi vào 111, 27,97% / 25,56% vào 011. Trường hợp ít nhất một photo chọn sai chỉ chiếm 4,12% / 6,04%. Các phép so hai tên thường dễ hơn chọn một tên giữa 32.875 từ. Nhãn dùng để tạo câu hỏi sau khi chấm, chưa có quy tắc suy luận tìm đúng cặp tên. Chưa thể kết luận đây là nguyên nhân nhân quả duy nhất, rằng photo không có bối cảnh gây nhiễu hay rằng CLIP tự biết được tên cần so.

### Kiểm chứng KD-SBIR

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
|P376|76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
|Hai bản|77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|

A100 qua training-free.ipynb, chạy error_triad.py sau ce_language.py và open_encode.py. Với mọi sketch và cả hai độ sâu, độ lệch tổng các phần so 100−AP dưới 3,84 × 10⁻¹³. Kiểm tra bằng liệt kê trực tiếp trên ba truy vấn ở lô đầu mỗi split, lệch dưới 2,14 × 10⁻¹³. Ba worker chấm KD, sai số dưới 0,000020 điểm. Giữ ảnh trùng, bootstrap ghép lớp 10.000 lần, seed 42. Chưa hiệu chỉnh nhiều phép. Không dùng TU-Berlin. Không có công thức truy hồi mới ở thí nghiệm này.
