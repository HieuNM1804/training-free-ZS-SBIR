# Chẵn lẻ cải thiện điểm ở kéo nhưng chưa giải thích hiệu quả tô ở toàn tập

[Giao thức a18dcf03](NEGATIVE_SPACE_PROTOCOL.md) · [Mã hóa c740ca2d](patchstudy/negative_space_encode.py) · [Chấm 9bc89032](patchstudy/negative_space.py) · Mã hóa [1](patchstudy/negative_space_encode_1.json), [2](patchstudy/negative_space_encode_2.json) · Kết quả [1](patchstudy/negative_space_1.json), [2](patchstudy/negative_space_2.json)

**Dừng quy tắc đếm giao cắt để xác định vị trí cần giữ trắng.** Dùng tám hướng tia, với mỗi pixel trắng trong vùng bao quanh, giảm mức tô theo tỷ lệ tia gặp số đoạn mực lẻ. Phần xám giữ lại ở sketch trung vị là 66,87% / 65,92%, bỏ 66 / 9 sketch không có vùng tô khi tính tỷ lệ, giữ đủ khi đánh giá.

## Toàn bộ Sketchy

| Biến thể | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| Chẵn lẻ |76,815 / 82,94 / 6,21 / 58,46|77,383 / 75,50 / 5,13 / 36,52|
| Giảm đều, cùng tổng mỗi hình |76,564 / 82,81 / 6,18 / 59,44|76,752 / 74,78 / 5,56 / 39,40|
| Ưu tiên vị trí chẵn trong từng ô |76,449 / 82,73 / 6,35 / 57,91|77,040 / 75,07 / 5,18 / 38,03|
| Tráo mức tô trong từng ô |76,581 / 82,85 / 6,37 / 60,24|77,588 / 75,50 / 4,99 / 35,91|
| Chỉ tô theo phần chẵn |76,308 / 82,35 / 6,31 / 58,70|75,824 / 73,96 / 5,40 / 39,56|
| Giảm đồng đều còn một nửa |76,818 / 83,01 / 6,22 / 60,03|76,372 / 74,49 / 5,56 / 39,11|
| Tô hết ở các pixel trắng |75,720 / 82,02 / 6,20 / 58,59|76,886 / 74,81 / 5,48 / 39,60|

Trắng là phần trăm truy vấn không có ảnh đúng trong 200 kết quả. Hạng đầu lấy trung bình, trung vị là 1. Hai đối chứng ưu tiên vị trí chẵn và tráo giữ đúng đa tập mức tô của chẵn lẻ trong từng patch, chỉ tráo trong vùng trắng được bao quanh. Chúng vẫn giữ ảnh hưởng của quy tắc lên lượng và phân bố mức tô theo ô. Chỉ kiểm tra phần lợi ích riêng của gán vị trí bên trong vùng đó.

| Chẵn lẻ trừ đối chứng | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---:|---:|
| FP |+7,66 [4,81, 10,67]|+12,69 [7,81, 17,51]|
| P376 |+0,37 [−1,37, 2,62]|+2,06 [−0,46, 4,71]|
| Cùng tổng |+0,25 [−0,64, 1,21]|+0,63 [−0,80, 2,03]|
| Ưu tiên chẵn |+0,37 [−0,07, 0,84]|+0,34 [−0,38, 1,07]|
| Tráo |+0,23 [−0,43, 0,97]|−0,21 [−1,45, 0,90]|
| Giảm còn một nửa |−0,002 [−0,88, 0,92]|+1,01 [−0,85, 3,02]|

Thắng P376 trên 12/25 và 13/21 lớp. Trong [nhóm FP mạnh nhưng P376 trắng](DIRECT_GAP_RESULTS.md), khôi phục mức mạnh cho 86/217 và 53/161 sketch, so với tráo 85 và 49. Chiều ngược lại giữ 34/51 và 78/91 so với tráo 35 và 78. Trên nhóm khó theo P376 [đã chia nguồn](FILL_LOCATION_RESULTS.md), chênh so P376 +2,49 [−3,29, 10,70] / +9,58 [6,11, 13,63]. So tráo chỉ +0,68 [−1,22, 2,65] / −1,84 [−5,41, 0,54]. Trần hậu kiểm biết AP từng sketch khi chọn giữa P376 và chẵn lẻ đạt 80,48 / 81,81. Chọn một bản cho cả lớp theo nhãn đạt 78,34 / 78,82. Không dùng hai dòng này để nhận kết quả.

## Kiểm tra dự đoán trong cùng lớp

Xếp cặp sketch cùng lớp theo tỷ lệ lượng xám h giữ lại. Tỷ lệ h cao hơn đi cùng ảnh hưởng AP tốt hơn của tô toàn phần so P376 chỉ là 50,57 [49,06, 52,03] / 50,98 [49,86, 52,01]%. Khi giữ cùng bậc log₂ tổng lượng tô gốc, còn 892.536 / 811.495 cặp, tỷ lệ là 50,07 [48,44, 51,63] / 50,85 [49,75, 51,84]%. Mỗi lớp một phiếu cho 49,99 / 50,61%. Số lượng cặp lớn do dùng lại sketch, CI lấy mẫu lại theo lớp.

Ở scissors, P376 đạt 82,18 / 88,89, tô toàn phần 76,14 / 80,34, chẵn lẻ 83,71 / 89,25 và tráo 79,65 / 86,32. Ở wheelchair, chẵn lẻ chỉ đạt 83,28 / 89,81 so với P376 87,67 / 93,27. Ở ray, tráo vẫn cho 66,24 so với chẵn lẻ 64,46 và P376 41,36. Các lớp này đã được quan sát khi nêu giả thuyết. Chưa có nhãn vùng rỗng để kiểm tra pixel.

## Kiểm chứng

Dùng [đầu vào lượt trước](FILL_MEAN_RESULTS.md) trên A100 qua training-free.ipynb. Với PYTHONPATH trỏ tới ab_src, chạy `python -Bu ../patchstudy/negative_space_encode.py > negative_space_encode.log` rồi `python -Bu ../patchstudy/negative_space.py > negative_space.log`. 10 worker. So 963 vị trí trống trên hình đơn, hình có lỗ và hai trường mực giả với cách đếm tia trực tiếp. Thử 12 cặp mỗi split từ pixel với photo điểm cao hơn ở cả 24 trường hợp, thêm bớt, đảo, nhân bản gallery và thay đổi các sketch cùng lô. Dựng lại đặc trưng độc lập, sai số tuyệt đối tối đa 2,32e−7 / 3,38e−7 với ngưỡng 2e−4.

Toàn bộ 14.179 / 12.694 truy vấn và 17.100 / 12.552 photo, giữ bản trùng. [KD-SBIR](ab_src/tf_sbir/metrics.py) trên [thứ hạng đơn điệu](patchstudy/ranking_depth.py) của chẵn lẻ ở hai độ sâu khớp công thức theo hạng trong 0,000019 điểm phần trăm từng truy vấn. Đối chứng tính từ hạng. Seed 42 cho hoán vị mức tô, phá hòa và bootstrap ghép lớp 10.000 lần. Hai tập phát triển đã xem nhiều lần, không hiệu chỉnh đa kiểm định, không mở TU-Berlin.
