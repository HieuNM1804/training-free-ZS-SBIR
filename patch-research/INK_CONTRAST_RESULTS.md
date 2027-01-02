# Vị trí xóa có tín hiệu nhưng chưa cạnh tranh với hai bản

[Giao thức 155a7b89](INK_CONTRAST_PROTOCOL.md) · [Mã 2f4069e5](patchstudy/ink_contrast.py) · [Ext-1](patchstudy/ink_contrast_1.json) · [Ext-2](patchstudy/ink_contrast_2.json) · [Các lần xóa](STROKE_WITNESS_RESULTS.md)

**Không chọn làm phương pháp chính.** So P376, nhân q(w) với độ lệch chuẩn của log xác suất w qua từng lần xóa trên sketch gốc làm mAP tăng 1,07 [0,75, 1,45] / 0,59 [0,19, 1,06]. AP tăng ở 23/25 và 17/21 lớp. Nhưng so với [hai bản](SKETCH_CLOSURE_RESULTS.md), mAP còn kém 0,35 / 2,18 điểm, với 16,61 / 16,31 lượt bổ sung qua transformer thay vì một. Các ô xóa dùng lại đầu ra phép chiếu convolution cho các vùng không đổi.

| Cách chấm | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP cosine|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Độ lệch chuẩn log xác suất|77,511 / 82,987 / 6,883 / 74,119|75,915 / 73,969 / 5,073 / 37,679|
|Đổi Q sang FP qua từ|77,969 / 80,757 / 8,682 / 90,692|69,106 / 67,703 / 11,698 / 78,029|
|Trung bình các bản xóa|75,876 / 82,267 / 7,067 / 78,652|75,038 / 72,863 / 5,459 / 40,299|
|Độ lệch chuẩn logit|77,354 / 82,880 / 6,926 / 73,637|75,750 / 73,801 / 5,176 / 38,261|
|RMS thay đổi so hình nguyên|77,513 / 82,894 / 6,855 / 73,255|75,776 / 73,886 / 5,113 / 37,516|
|Tráo trọng số theo ID|76,154 / 81,783 / 6,926 / 71,460|74,959 / 72,990 / 5,239 / 38,711|
|Gán theo thứ tự q|76,662 / 81,863 / 7,010 / 74,109|74,948 / 73,120 / 5,247 / 38,040|
|Nghịch đảo|74,181 / 80,252 / 7,737 / 71,571|73,539 / 71,362 / 5,633 / 39,679|
|Gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|

Trắng là phần trăm truy vấn có 0 ảnh đúng trong 200 vị trí đầu. Điểm là tích vô hướng với phân bố B của photo trừ FP cosine. Đổi Q sang FP qua từ giữ nguyên B. Mọi bản xóa xử lý độc lập trên một sketch. Trọng số mới làm thay đổi từ dẫn đầu của 21,7% / 21,8% truy vấn, khoảng cách biến thiên toàn phần trung bình 0,204 / 0,204.

| Phép thử trừ đối chứng về mAP | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---|---|
|FP cosine|+8,35 [5,86, 10,86]|+11,22 [7,28, 15,44]|
|P376|+1,07 [0,75, 1,45]|+0,59 [0,19, 1,06]|
|Đổi Q sang FP qua từ|−0,46 [−3,19, 2,02]|+6,81 [1,20, 13,39]|
|Trung bình các bản xóa|+1,64 [1,14, 2,18]|+0,88 [0,20, 1,71]|
|Độ lệch chuẩn logit|+0,16 [0,06, 0,27]|+0,16 [−0,13, 0,51]|
|RMS thay đổi so hình nguyên|−0,00 [−0,11, 0,09]|+0,14 [0,01, 0,26]|
|Tráo trọng số theo ID|+1,36 [0,64, 2,13]|+0,96 [−0,32, 2,11]|
|Gán theo thứ tự q|+0,85 [0,50, 1,23]|+0,97 [0,47, 1,53]|
|Nghịch đảo|+3,33 [2,54, 4,24]|+2,38 [1,43, 3,49]|
|Gốc và tô|−0,35 [−1,78, 0,85]|−2,18 [−3,99, −0,55]|

## Điều gì đã và chưa tách được?

- So với gán cùng bộ trọng số theo thứ tự ban đầu q, tăng 0,85 / 0,97 điểm. Chỉ làm sắc phân bố theo thứ tự cũ chưa tái hiện kết quả. So với trọng số tráo ID, khoảng tin cậy Ext-2 chứa 0.
- So logit thô, lợi thế tách ảnh hưởng của mẫu số chỉ rõ ở Ext-1. So RMS của thay đổi log xác suất từ ảnh gốc, lợi thế chỉ rõ ở Ext-2. Chưa thể gán mức tăng chung cho sự phụ thuộc riêng vào vị trí xóa.
- So P376, precision ở hạng 100 photo đúng đầu tiên tăng 0,75 / 0,55 và ở số còn lại tăng 1,13 / 1,03. Hai nhóm photo này thay đổi theo cách chấm. Chỉ 16/217 và 6/161 truy vấn FP mạnh, P376 trắng vượt trở lại mốc ngẫu nhiên, so với 54 và 26 của hai bản. Nhóm đối nghịch giữ được 49/51 và 82/91. Mức giảm tỷ lệ trắng −0,15 [−0,41, 0,11] / −0,21 [−0,53, 0,04] điểm phần trăm có thể nhỏ.
- Cần tách thiên lệch do hình học từ vựng, mức thay đổi chung của vector và hướng biến đổi riêng của nét trước khi nhận bằng chứng về định vị.

## Kiểm chứng

Đọc lại pipeline từ pixel với 12 cặp mỗi split. Thêm từng photo đứng đầu có điểm cao hơn, bớt, đảo và nhân đôi ảnh và sketch. Lỗi lớn nhất kể cả so với cache dưới 9,39 × 10⁻⁷. Đảo thứ tự ô xóa sai số dưới 6 × 10⁻¹⁷. Đối chiếu công thức RMS mọi cặp xóa trên ba mẫu mỗi tập sai số dưới 9 × 10⁻¹⁶. Tám cấu hình qua KD-SBIR, lệch từng truy vấn dưới 0,000022 điểm. CI ghép lớp 10.000 lần, seed 42, chưa hiệu chỉnh nhiều phép thử. Chạy ink_contrast.py sau stroke_erase.py và open_encode.py trong thư mục đầu ra của training-free.ipynb, A100 40 GB và 8 worker chấm. Không dùng TU-Berlin.
