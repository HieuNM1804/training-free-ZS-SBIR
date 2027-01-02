# Làm nét tương phản mạnh hơn không tái hiện ưu thế của bản vẽ nhiều đường biên

[Giao thức 7445b2b4](INK_STRENGTH_PROTOCOL.md) · [Biến đổi 9d15af03](patchstudy/ink_strength_encode.py) · [Đánh giá 182cc1da](patchstudy/ink_strength_grade.py) · Mã hóa [1](patchstudy/ink_strength_encode_1.json), [2](patchstudy/ink_strength_encode_2.json) · Kết quả [1](patchstudy/ink_strength_grade_1.json), [2](patchstudy/ink_strength_grade_2.json)

**Dừng tăng tương phản.** Giữ nguyên tổng độ đen và mọi vị trí thuộc nét theo ngưỡng 1/2. Tăng độ tương phản trung bình ngang qua biên lên 0,979 / 0,978 từ 0,648 / 0,652. FP đổi −0,38 / −0,31 điểm, P376 đổi −0,18 / +0,55. Khoảng 95% của cả bốn hiệu ứng đều chứa 0. So đen trắng thông thường, chênh tuyệt đối dưới 0,08 điểm. Kết quả chưa cho thấy chuyển mực riêng có ích. Không dò tiếp mức đậm.

## Cùng ảnh nguồn, các bản vẽ khác nhau

P đếm số cạnh ngang dọc nối hai phía của ngưỡng 1/2. C là độ tương phản trung bình trên các cạnh đó. Tổng lượng cạnh T đã dùng [lần trước](FOCUS_TRANSFER_RESULTS.md) bằng P C cộng biến thiên trong từng phía của ngưỡng. P có thể đổi do kích thước, khoảng cách nét, răng cưa, mức chi tiết. Không tách được các yếu tố đó bằng P. Mọi điểm được tính độc lập trước khi so theo nguồn, lấy trung bình trong nguồn rồi trung bình đều các nguồn còn cặp.

| Chênh AP | P cao | C cao | P cao nhưng C thấp | P cao khi C gần bằng | C cao khi P gần bằng |
|---|---|---|---|---|---|
|FP Ext-1|+3,31 [1,39, 5,00]|+1,05 [−0,48, 2,55]|+1,92 [−0,64, 4,37]|+3,30 [1,40, 4,97]|+0,76 [−1,00, 2,55]|
|P376 Ext-1|+3,22 [1,48, 4,75]|+0,75 [−0,75, 2,26]|+2,08 [−0,21, 4,20]|+3,17 [1,42, 4,68]|+0,57 [−1,06, 2,23]|
|FP Ext-2|+5,62 [3,75, 7,62]|+0,19 [−1,41, 2,02]|+5,24 [2,68, 7,77]|+5,69 [3,80, 7,70]|+0,29 [−1,48, 2,37]|
|P376 Ext-2|+4,69 [3,17, 6,13]|−0,31 [−1,77, 1,08]|+4,87 [2,63, 7,09]|+4,77 [3,26, 6,21]|−0,07 [−1,86, 1,75]|

Có 18.231 / 17.414 cặp ngược chiều. Ưu thế của bản P cao dù C thấp rõ hơn ở Ext-2, CI Ext-1 chứa 0. Ghép theo độ chênh C ≤ 0,05 vẫn cho AP cao hơn ở bản P cao cả bốn hàng. Khi tỷ số P lớn trên nhỏ ≤ 1,05 còn 2.966 / 2.906 cặp. Không thấy ưu thế rõ của C cao. Quan sát trên hai bản khác người không chỉ ra cách làm tăng điểm một sketch đầu vào.

## Cùng một hình, thay tương phản

Mức tăng của tổng T khi chuyển mực chỉ khoảng 1% vì phần biến thiên trong hai phía của ngưỡng giảm khi tương phản ngay biên tăng. Các giá trị T gốc 1.834,74 / 1.832,42 trở thành 1.852,66 / 1.851,83. Vì vậy đây không phải kiểm tra mọi cách tăng T. Cột C thấp xét dưới trung vị của bản gốc ở từng split. Cột còn lại gồm bằng trung vị.

| Chuyển mực | So gốc | So đen trắng | So gốc, C thấp | So gốc, C cao |
|---|---|---|---|---|
|FP Ext-1|−0,38 [−0,91, 0,12]|+0,06 [−0,01, 0,13]|−0,54 [−1,18, 0,06]|−0,22 [−0,81, 0,26]|
|P376 Ext-1|−0,18 [−0,89, 0,52]|+0,05 [−0,03, 0,14]|−0,24 [−1,04, 0,62]|−0,12 [−0,87, 0,58]|
|FP Ext-2|−0,31 [−1,29, 0,59]|+0,07 [−0,04, 0,19]|−0,09 [−1,05, 0,83]|−0,53 [−1,83, 0,52]|
|P376 Ext-2|+0,55 [−0,53, 1,67]|−0,01 [−0,12, 0,11]|+0,82 [−0,67, 2,32]|+0,27 [−0,65, 1,20]|

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP gốc|69,159 / 76,854 / 3,512 / 38,053|64,691 / 61,531 / 2,600 / 21,009|
|FP chuyển mực|68,776 / 76,360 / 3,618 / 39,091|64,385 / 61,216 / 2,694 / 21,971|
|FP đen trắng|68,715 / 76,301 / 3,653 / 39,370|64,316 / 61,148 / 2,741 / 22,171|
|FP giảm tương phản vùng chuyển|68,639 / 76,247 / 3,900 / 39,817|63,803 / 60,599 / 3,001 / 24,237|
|FP nửa bước về đen trắng|69,130 / 76,768 / 3,505 / 37,894|64,741 / 61,590 / 2,552 / 21,180|
|P376 gốc|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 chuyển mực|76,261 / 82,151 / 7,412 / 78,896|75,870 / 73,850 / 5,333 / 39,510|
|P376 đen trắng|76,211 / 82,136 / 7,476 / 79,376|75,882 / 73,873 / 5,310 / 39,594|
|P376 giảm tương phản vùng chuyển|75,961 / 81,725 / 7,687 / 78,854|74,595 / 72,720 / 5,759 / 41,984|
|P376 nửa bước về đen trắng|76,530 / 82,303 / 7,173 / 76,223|75,602 / 73,632 / 5,302 / 38,456|
|P376 gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|

## Kiểm chứng

Dùng training-free.ipynb với A100, 10 worker nạp ảnh, 9 worker chạy KD-SBIR. Sau focus_encode.py và open_encode.py, chạy ink_strength_encode.py rồi ink_strength_grade.py. Cả 26.873 đầu vào đều đơn sắc và có biên. Sai số tổng độ đen trước chuyển float32 dưới 1,82 × 10⁻¹². Kiểm tra mặt nạ tại float64 và khi ép độ đen về float32. Đặc trưng bản gốc lệch cache dưới 2,23 × 10⁻⁶. FP tính lại hai vector theo lô, cosine float64, chênh các chỉ số với bảng FP cũ dưới 0,002 điểm do thay đổi số học trên cặp sát điểm.

Dựng lại từ pixel ở 12 cặp mỗi split và mỗi đầu đọc, thêm ứng viên điểm cao hơn ở tất cả, lặp, bỏ, đảo và đổi các sketch cùng lô. Sai khác điểm tối đa dưới 1,22 × 10⁻⁶. Chấm lại 11 hàng từng split với KD-SBIR, sai khác AP và precision theo truy vấn dưới 0,000022 điểm. Giữ ảnh trùng. Bootstrap 10.000 lượt theo lớp, seed 42. Hai split đã dùng nhiều lần trong phát triển. Không mở TU-Berlin.
