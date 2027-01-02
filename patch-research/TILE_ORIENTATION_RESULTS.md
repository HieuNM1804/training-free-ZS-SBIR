# Nhận diện hướng gốc làm mất lợi thế của những tên mạnh ở cả hai ảnh

[Giao thức ab4772bf](TILE_ORIENTATION_PROTOCOL.md) · [Mã hóa d5a5096e](patchstudy/tile_encode.py) · [Chấm a6fc0fac](patchstudy/tile_grade.py) · [Đối chiếu lỗi](patchstudy/inversion_change.py) · Mã hóa [1](patchstudy/tile_encode_1.json), [2](patchstudy/tile_encode_2.json) · Kết quả [1](patchstudy/tile_grade_1.json), [2](patchstudy/tile_grade_2.json)

**Dừng phương pháp.** Xếp bằng xác suất nhận ra hướng gốc khi cho một từ của photo đạt 60,71 / 62,85. So P376 chênh −15,73 [−19,26, −12,48] và −12,47 [−18,51, −6,33]. So với chính đa tập trọng số được sắp theo thứ tự xác suất sketch ban đầu, chênh −6,12 [−8,42, −4,03] / −8,79 [−13,48, −2,83].

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Tái hiện q gốc|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Nhận dạng hướng trong ô|60,710 / 73,070 / 10,001 / 123,200|62,851 / 59,371 / 8,894 / 77,776|
|Chỉ đổi địa chỉ ô|61,576 / 74,243 / 8,893 / 110,455|64,184 / 60,692 / 7,878 / 66,628|
|Đổi hướng toàn hình|49,928 / 56,839 / 21,447 / 315,742|46,405 / 43,087 / 22,885 / 246,007|
|Gán lại theo thứ tự q|66,825 / 80,120 / 6,122 / 68,231|71,644 / 67,208 / 4,735 / 36,504|
|Gán tráo|6,858 / 5,215 / 62,318 / 639,405|6,747 / 4,421 / 56,420 / 538,011|
|Chia sau khi cộng|71,903 / 77,756 / 9,359 / 122,269|69,249 / 67,423 / 7,531 / 71,574|
|Trung bình 8 hướng trong ô|68,189 / 76,050 / 8,724 / 88,033|66,566 / 63,873 / 8,705 / 62,872|

## Thay đổi trong các nhóm xếp sai

[Phân hoạch](INVERSION_TERMS_RESULTS.md) dùng tên sau khi khóa thứ hạng. Khi đánh giá bất kỳ hàng nào, cố định quyết định nhóm và top 32 của từng ảnh ở P376 gốc, đo thay đổi của **phần mất** so với P376. Số dương là tệ hơn. Mẫu số AP@200 và tập cặp đảo thay đổi theo thứ hạng. Việc một nhóm giảm có thể đi cùng tăng số truy vấn trắng.

| Nhóm | Ext-1 | Ext-2 |
|---|---:|---:|
|111 C, chỉ photo có tên trong 32|+2,38 [1,41, 3,46]|+0,31 [−0,42, 1,08]|
|111 C, chỉ sketch|+1,88 [0,97, 3,07]|+0,22 [0,03, 0,59]|
|111 C, cả hai|+8,01 [5,72, 10,59]|+4,31 [1,91, 7,31]|
|111 C, không bên nào|+0,16 [0,06, 0,28]|+0,11 [−0,06, 0,32]|
|111 A|−0,21 [−0,38, −0,08]|+0,09 [−0,00, 0,26]|
|111 B|+1,02 [0,26, 1,95]|+2,64 [1,22, 4,43]|
|011|−1,67 [−2,19, −1,21]|−1,97 [−3,37, −0,78]|
|Có photo sai|−0,06 [−0,20, 0,09]|−0,16 [−0,75, 0,56]|
|Thiếu tên|+4,22 [3,11, 5,54]|+3,32 [−0,09, 6,82]|
|Trắng|0,00 [0,00, 0,00]|+3,61 [1,51, 5,73]|

Phần mất trong nhóm muốn sửa tăng 2,38 / 0,31. Chi phí lớn nhất thuộc về trường hợp tên đúng nằm trong 32 từ đầu cả hai phía dù hai tên đã ủng hộ photo đúng. Ngay cả đối chứng chỉ đổi thứ tự gán cũng chưa khôi phục P376. Trong 217 / 161 sketch FP mạnh nhưng P376 trắng, có lại 64 / 35 truy vấn mạnh theo ngưỡng ngẫu nhiên. Chiều ngược lại chỉ giữ 25/51 và 46/91. Không có bằng chứng cho việc thay phân bố từ bằng nhận diện hướng.

## Kiểm chứng

Số cặp pixel cùng là mực ở hai mép ô giảm từ 92,29 / 93,43 xuống 10,06 / 10,36 khi quay 90 độ trong mỗi ô. Trên 7 biến đổi khác gốc, 99,93% / 99,93% lượt có ít kết nối hơn. Tổng từng kênh mỗi patch giữ nguyên toàn bộ tập. Góc chi tiết cũng đổi, không thể coi là chỉ thay liên tục nét. Dựng lại kết quả convolution từ pixel cho 3 kiểu biến đổi × 8 đối xứng trên 4 sketch mỗi split, sai số đo được bằng 0. Đầu đọc Q gốc và lật ngang lệch cache dưới 1,54 × 10⁻⁶.

Chạy tile_encode.py và tile_grade.py sau open_encode.py và mirror_encode.py trong thư mục đầu ra qua training-free.ipynb, A100 40 GB, 10 worker nạp ảnh và 9 worker chấm KD-SBIR. Hai mươi hai trạng thái duy nhất mỗi sketch cho ba nhóm thử. Chỉ cần tám trạng thái cho phương pháp chính. Chấm lại 11 hàng trên gallery đủ có bản trùng, sai lệch lớn nhất theo truy vấn dưới 0,000023 điểm. Dựng lại từ pixel ở 12 cặp mỗi split, thêm đối thủ điểm cao hơn ở cả 24, xóa, đảo, nhân đôi ảnh và đổi các sketch cùng lô. Điểm lệch dưới 2,53 × 10⁻⁶. Tổng phân bổ mất lệch dưới 2 × 10⁻¹³. Bootstrap ghép lớp 10.000 lần seed 42, không hiệu chỉnh nhiều thử nghiệm. Không dùng TU-Berlin.
