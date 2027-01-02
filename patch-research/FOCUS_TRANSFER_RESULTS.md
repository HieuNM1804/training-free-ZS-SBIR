# Tương quan giữa nhiều bản vẽ không đủ để quyết định trên một hình

[Giao thức d06d4270](FOCUS_TRANSFER_PROTOCOL.md) · [Mã hóa 0fc0caf0](patchstudy/focus_encode.py) · [Chấm fe3b94e3](patchstudy/focus_grade.py) · Mã hóa [1](patchstudy/focus_encode_1.json), [2](patchstudy/focus_encode_2.json) · Kết quả [1](patchstudy/focus_grade_1.json), [2](patchstudy/focus_grade_2.json)

**Dừng chọn hướng có attention tập trung hơn.** Cùng một phác thảo, giữa bản gốc và bản lật ngang, chọn bản có mức trải M thấp hơn kém trung bình điểm ở cả bốn hàng. Ngay cả dùng AP thật để quyết định bản tốt hơn, FP tăng tối đa 3,38 / 4,20 điểm với hai lựa chọn này.

## Bản vẽ khác của cùng ảnh nguồn

M và E là số ô hiệu dụng của attention và lượng cạnh, bằng nghịch đảo tổng bình phương các tỷ trọng. D = M − E. Với bản gốc Ext-1 / Ext-2, trung bình E là 12,10 / 12,01. M của FP là 17,51 / 18,17, M của P376 là 25,46 / 25,70. F là tỷ lệ attention trên ô phẳng. So sánh chênh AP theo hướng tăng của đại lượng ghi ở đầu cột, lấy đều cặp trong mỗi nguồn và đều nguồn có cặp. Mỗi truy vấn được chấm riêng trước khi biết nguồn.

| Mô hình | D tăng, mọi cặp | M tăng, ghép theo E | Số cặp ghép chặt | M tăng, ghép chặt | Tổng lượng cạnh tăng, mọi cặp |
|---|---|---|---:|---|---|
|FP Ext-1|−4,89 [−6,56, −3,24]|−5,36 [−8,04, −2,86]|357|−2,27 [−6,67, 2,15]|+3,28 [1,37, 4,95]|
|P376 Ext-1|−1,28 [−2,81, 0,26]|−2,08 [−5,20, 0,94]|357|−0,95 [−5,95, 3,93]|+3,22 [1,48, 4,73]|
|FP Ext-2|−1,88 [−3,86, 0,09]|−1,62 [−4,36, 1,35]|374|−1,90 [−5,73, 1,83]|+5,69 [3,79, 7,75]|
|P376 Ext-2|−0,33 [−1,44, 0,66]|+1,07 [−1,17, 3,44]|374|+1,88 [−2,88, 6,58]|+4,68 [3,14, 6,17]|

Ghép theo E yêu cầu cùng số ô phẳng và |ΔE| ≤ 1, có 1.018 / 1.063 cặp từ 771 / 758 nguồn. Ghép chặt thêm điều kiện tỷ số tổng lượng cạnh ≤ 1,1. Cột cuối so tổng độ lớn sai phân pixel, không đếm số nét bút. Nó liên hệ dương với AP trên cả bốn hàng. Không suy ra làm đậm hay thêm nét tự động sẽ có lợi. Khi ghép chặt, số cặp giảm đáng kể, khoảng tin cậy rộng hơn. Không kết luận tổng lượng cạnh giải thích toàn bộ hiệu ứng M.

## Lật cùng một bản, giữ lượng cạnh và bố trí tương ứng

Tỷ lệ đúng cân bằng hai nhóm thắng là gốc hoặc lật, loại hòa AP ở hai cột đầu, dự đoán hòa tính nửa. Ba cột cuối ghi AP ở bản M lớn trừ bản M nhỏ. Hai nhóm cuối chia theo chiều thay đổi M và F.

| Hàng | Chọn M thấp, % | Chọn F thấp, % | M tăng | M và F cùng chiều | M và F ngược chiều |
|---|---|---|---|---|---|
|FP Ext-1|52,01 [50,15, 53,97]|50,28 [48,56, 51,87]|−0,73 [−1,24, −0,22]|−1,01 [−1,70, −0,34]|−0,17 [−0,73, 0,41]|
|P376 Ext-1|51,64 [50,31, 53,03]|49,01 [47,08, 50,90]|−0,20 [−0,56, 0,13]|−0,25 [−0,71, 0,17]|−0,11 [−0,64, 0,47]|
|FP Ext-2|52,19 [50,52, 53,94]|51,35 [50,23, 52,57]|−0,28 [−0,84, 0,25]|−0,32 [−1,09, 0,37]|−0,20 [−0,85, 0,48]|
|P376 Ext-2|49,78 [48,30, 51,27]|50,29 [48,99, 51,67]|+0,13 [−0,25, 0,52]|+0,21 [−0,31, 0,71]|−0,02 [−0,77, 0,71]|

| Hàng | Chọn M trừ gốc | Trừ chọn đều | Trừ trung bình điểm | Trần trừ gốc |
|---|---|---|---|---|
|FP Ext-1|+0,31 [0,03, 0,59]|+0,36 [0,11, 0,62]|−0,30 [−0,57, −0,03]|+3,38 [2,96, 3,84]|
|P376 Ext-1|+0,06 [−0,14, 0,27]|+0,10 [−0,06, 0,28]|−0,87 [−1,06, −0,68]|+3,12 [2,67, 3,62]|
|FP Ext-2|+0,21 [−0,11, 0,51]|+0,14 [−0,13, 0,42]|−0,49 [−0,81, −0,15]|+4,20 [3,70, 4,71]|
|P376 Ext-2|−0,16 [−0,43, 0,10]|−0,07 [−0,26, 0,12]|−1,09 [−1,38, −0,82]|+4,23 [3,52, 4,95]|

Trần chỉ áp dụng khi trả về đúng một trong hai thứ hạng. Chọn đều là trung bình chỉ số của hai lần trả về. Trung bình điểm là xếp hạng sau khi lấy trung bình hai độ tương tự trên cùng cặp ảnh. Chỉ dùng nhãn ở đánh giá và trần.

## Điểm và kiểm tra

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP gốc|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|FP lật|69,050 / 76,675 / 3,583 / 38,028|64,828 / 61,572 / 2,560 / 20,914|
|FP chọn F thấp|69,411 / 77,042 / 3,618 / 38,073|64,838 / 61,633 / 2,631 / 21,554|
|FP chọn M thấp|69,467 / 77,030 / 3,604 / 38,024|64,901 / 61,763 / 2,663 / 21,448|
|FP kỳ vọng chọn đều|69,104 / 76,764 / 3,547 / 38,040|64,760 / 61,552 / 2,580 / 20,962|
|FP trung bình điểm|69,765 / 77,545 / 3,265 / 35,403|65,389 / 62,164 / 2,222 / 19,099|
|FP chọn bằng AP thật|72,543 / 80,363 / 2,765 / 29,240|68,896 / 65,490 / 1,583 / 15,805|
|P376 gốc|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 lật|76,360 / 82,166 / 7,208 / 75,225|75,130 / 73,169 / 5,168 / 39,636|
|P376 chọn F thấp|76,466 / 82,230 / 7,003 / 73,621|75,152 / 73,173 / 5,184 / 39,732|
|P376 chọn M thấp|76,502 / 82,258 / 7,053 / 73,610|75,160 / 73,176 / 5,223 / 38,654|
|P376 kỳ vọng chọn đều|76,401 / 82,192 / 7,120 / 74,658|75,226 / 73,228 / 5,227 / 38,860|
|P376 trung bình điểm|77,370 / 83,324 / 6,735 / 69,956|76,254 / 74,283 / 4,845 / 36,109|
|P376 chọn bằng AP thật|79,566 / 85,599 / 5,572 / 57,409|79,549 / 77,231 / 3,332 / 28,327|

Sau mirror_encode.py và các cache FP, P376, chạy focus_encode.py rồi focus_grade.py từ cùng thư mục trên A100 qua training-free.ipynb. Mười worker nạp hình. Sai khác đặc trưng với đầu đọc đã lưu dưới 2,26 × 10⁻⁶. Kiểm tra dựng lại từ pixel 12 cặp mỗi split, thêm ứng viên điểm cao hơn trong cả 24 trường hợp cho mỗi bộ chọn M, thay đổi sketch cùng lô, lặp, xóa, đảo photo. Sai khác điểm tối đa 2,18 × 10⁻⁶ trên mẫu. Các cặp rất sát ngưỡng đổi hướng có thể nhạy sai số. Chấm lại mười thứ hạng mỗi split với KD-SBIR bằng chín worker, lệch từng truy vấn dưới 0,000024 điểm, kiểm tra chọn đúng hàng trên toàn bộ truy vấn. Giữ bản trùng, phá hòa seed 42. Khoảng 95% bootstrap 10.000 lượt theo lớp seed 42. Cả hai split đã dùng phát triển, chưa hiệu chỉnh nhiều phép, không mở TU-Berlin.
