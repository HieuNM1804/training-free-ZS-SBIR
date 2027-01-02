# Ảnh đúng đến sớm hơn nhưng lớp đích có được nhận ra tốt hơn không?

[Thiết kế 043c2d54](EARLY_COVERAGE_PROTOCOL.md) · [Mã 38856626](patchstudy/early_coverage.py) · [Kiểm tra số học](patchstudy/coverage_probe.py) · [Ext-1](patchstudy/early_coverage_1.json) · [Ext-2](patchstudy/early_coverage_2.json)

**Không đi tiếp với phá pha để cứu hạng đầu.** Trên Ext-1, phần dư của hai bản bị phá đưa ảnh đúng lên sớm hơn trung bình 61,44 vị trí. Trong đó 60,49 vị trí đến từ việc danh sách đi qua nhiều lớp nhanh hơn. Trên Ext-2, sự thay đổi thứ tự của lớp đúng còn làm hạng đầu chậm hơn 7,79 vị trí, được bù bởi mức cải thiện 33,75 vị trí khi nhiều lớp đến sớm. Tỷ lệ đúng hạng 1 không tăng ở cả hai. Kết quả này không chứng minh mọi ảnh đúng tìm lại được đều do ngẫu nhiên.

## Thứ tự của lớp giữa các lớp khác

Gọi J là thứ tự của lớp đích trong danh sách các lớp theo lần xuất hiện đầu, chỉ dùng khi đánh giá. Nếu kết quả là năm ảnh chó, một ảnh mèo rồi một ảnh hổ và cần tìm hổ, J=3, còn hạng ảnh đúng đầu là 7. Gọi v(k) là hạng khi gặp lớp mới thứ k. Với mọi truy vấn, hạng ảnh đúng đầu đúng bằng v(J). Đo hiệu khi thay riêng J và riêng v, chia đều tương tác theo hai thứ tự. Hạng và tỷ lệ trắng càng nhỏ càng tốt, R@1 và R@10 càng cao càng tốt.

| Cách chấm | Ext-1 J / số lớp trong 200 / R@1 / R@10 | Ext-2 J / số lớp trong 200 / R@1 / R@10 |
|---|---|---|
|P376|2,03 / 2,56 / 78,50 / 86,16|1,90 / 3,31 / 69,85 / 84,02|
|FP|2,12 / 4,51 / 76,08 / 88,38|2,04 / 5,08 / 66,35 / 86,32|
|P376 gốc và tô|1,86 / 2,46 / 80,25 / 87,99|1,74 / 3,04 / 73,11 / 85,98|
|Dịch C|1,99 / 2,39 / 79,12 / 86,20|1,92 / 3,07 / 69,51 / 83,87|
|Phá D|1,96 / 6,72 / 77,60 / 86,53|1,89 / 5,25 / 67,73 / 81,85|
|Dư D so D′|2,03 / 9,82 / 76,72 / 87,93|1,95 / 7,70 / 69,61 / 84,33|

| So P376 | Ext-1 hạng đầu TB / Δ do v / Δ do J | Ext-2 hạng đầu TB / Δ do v / Δ do J |
|---|---|---|
|P376|74,09 / 0,00 / 0,00|38,08 / 0,00 / 0,00|
|FP|38,05 / −49,54 / 13,50|21,01 / −34,20 / 17,13|
|P376 gốc và tô|59,32 / 1,90 / −16,67|34,87 / 6,86 / −10,08|
|Dịch C|78,10 / 6,72 / −2,71|43,71 / 5,79 / −0,17|
|Phá D|19,69 / −46,99 / −7,41|17,80 / −22,58 / 2,30|
|Dư D so D′|12,65 / −60,49 / −0,95|12,12 / −33,75 / 7,79|

| So P376 | Ext-1 trắng % / Δ do v / Δ do J | Ext-2 trắng % / Δ do v / Δ do J |
|---|---|---|
|P376|7,03 / 0,00 / 0,00|5,29 / 0,00 / 0,00|
|FP|3,51 / −5,08 / 1,56|2,60 / −4,62 / 1,93|
|P376 gốc và tô|5,92 / 0,22 / −1,32|4,88 / 0,89 / −1,30|
|Dịch C|7,41 / 0,47 / −0,08|5,95 / 0,65 / 0,01|
|Phá D|2,48 / −5,10 / 0,54|1,95 / −3,54 / 0,20|
|Dư D so D′|1,47 / −6,46 / 0,90|1,17 / −5,23 / 1,11|

**Hai bản sketch gốc và tô** là trường hợp đáng chú ý. J giảm −0,17 [−0,29, −0,08] / −0,16 [−0,25, −0,09]. R@1 tăng +1,75 [0,47, 3,31] / +3,25 [1,45, 5,02] điểm phần trăm. Số lớp khác nhau đi qua trong 200 kết quả giảm nhẹ. Phần thay đổi hạng đầu do J là −16,67 [−32,35, −5,50] / −10,08 [−16,52, −4,44], dù phần do v có dấu bất lợi. Đây là bằng chứng liên quan tới nhận diện đối tượng cho **hai bản cùng nhau**. Chưa chứng minh cách xác định vùng tô có giá trị riêng hơn một biến đổi đơn giản. [Đã có đối chứng vị trí](SKETCH_CLOSURE_RESULTS.md).

## Khả năng sửa trường hợp khó

Mạnh khi số ảnh đúng trong 200 kết quả cao hơn phân vị 95% của phân bố siêu bội cho chính lớp đó. Cột mới mạnh chỉ đếm trong 997 / 671 trường hợp P376 trắng, cột mất tính các trường hợp P376 mạnh trở thành dưới hoặc bằng ngưỡng trong toàn bộ tập. Hai nhóm không đối xứng nên không lấy hiệu số đếm để suy ra thay đổi toàn tập. Lợi tối đa dùng đáp án để mỗi sketch lấy AP lớn hơn giữa cách đó và P376.

| Cách chấm | Ext-1 mạnh % / mới mạnh / mất / lợi tối đa | Ext-2 mạnh % / mới mạnh / mất / lợi tối đa |
|---|---|---|
|P376|88,46 / 0 / 0 / 0,00|86,99 / 0 / 0 / 0,00|
|FP|89,94 / 217 / 325 / 1,33|88,81 / 161 / 524 / 3,12|
|P376 gốc và tô|90,16 / 150 / 133 / 2,73|89,07 / 92 / 163 / 4,70|
|Dịch C|88,33 / 0 / 38 / 0,58|86,72 / 0 / 59 / 0,73|
|Phá D|90,80 / 251 / 261 / 0,32|88,42 / 154 / 470 / 3,06|
|Dư D so D′|92,41 / 329 / 151 / 0,09|89,36 / 182 / 432 / 2,89|

Với phần dư D so D′, 194 / 109 sketch được đưa từ trắng lên mạnh mà ngay cả FP chưa vượt ngưỡng. Nhưng nếu chọn một trong hai thứ hạng theo AP thật, mức tăng trần toàn tập chỉ +0,09 [0,04, 0,15] / +2,89 [1,58, 4,53]. Nhóm trắng cũ đóng góp +0,05 [0,02, 0,10] / +0,38 [0,21, 0,60]. Những đặc tính này giúp đánh giá chỉ số phụ. Không đề xuất cơ chế dựa vào hàng xóm hay điểm từ gallery. Các vị trí sau khi thay J và v chéo chỉ dùng cho đẳng thức, không phải bảng xếp hạng thật.

## Tái lập

Dùng [chấm lại KD-SBIR và kiểm tra tính độc lập từ pixel](COHERENT_SHIFT_RESULTS.md) của sáu hàng này. Trên A100 qua training-free.ipynb, từ cùng thư mục đầu ra, chạy `python -u ../patchstudy/early_coverage.py`. Tạo lại điểm từng cặp và kiểm đúng bộ sáu chỉ số ở mỗi hàng đến 10⁻⁷, đối chiếu mAP và P với trung bình KD của lần chạy gốc đến 10⁻⁴. Kiểm v(J) trên mọi sketch, không bỏ ảnh trùng. Seed 42 cho phá hòa và bootstrap ghép theo lớp 10.000 lượt. Hai split phát triển không độc lập, không mở TU-Berlin.

Lần đầu phép kiểm lại dừng ở FP Ext-2. Khi tính cosine FP float32 theo lô 256 thay vì 384, đúng một dòng trong các thống kê từng sketch khác (chỉ số 12.682 từ 0). mAP 64,6915301498 thay vì 64,6915305426. Đã khôi phục đúng lô 384, giữ nguyên ngưỡng kiểm tra và chạy lại cả hai split. Sai khác này không ảnh hưởng các nhận xét.
