# Nhiều tên đúng xuất hiện ở một ô, chọn theo vị trí xóa chưa phân biệt được tên cần nâng

[Giao thức fc494bb0](LOCATION_TEST_PROTOCOL.md) · [Điều kiện 46e021fa](patchstudy/location_test.py) · [Chấm a880458c](patchstudy/location_grade.py) · [Ext-1](patchstudy/location_grade_1.json) · [Ext-2](patchstudy/location_grade_2.json)

**Dừng cách xác nhận này.** Chọn một từ yếu của sketch mà ô cho xác suất cao nhất cũng là ô gây giảm xác suất lớn nhất khi xóa. Trong các từ được xác nhận, một photo chỉ được nâng một hạng tử theo [giới hạn cũ](PROPOSAL_BOUNDS_RESULTS.md). So với P376, mAP giảm 1,59 [1,30, 1,90] / 1,15 [0,62, 1,68] điểm, kém cả tráo nơi xóa và giữ cùng số tên rồi chọn theo q. Tăng so FP +5,69 [3,36, 8,06] / +9,48 [5,65, 13,56] không thể nhận là đóng góp vì P376 có sẵn lợi thế lớn hơn.

## Độ phủ của từ đích ở phía sketch

Có 3.887 / 4.451 truy vấn ánh xạ được một tên đơn nhưng tên đó không nằm trong 32 từ đầu của sketch Q. Trong nhóm này 2.571 / 3.005 truy vấn vẫn có tên đó trong 32 từ đầu của ít nhất một ô có mực. Điều kiện trùng vị trí chỉ cho phép nó trên 409 / 488 sketch. Mỗi ô số trong bảng ghi số tên yếu được phép trung bình trên toàn bộ sketch, sau đó là phần trăm tìm lại tên trong nhóm ngoài 32, trong nhóm hạng 33–512 và nhóm sau 512. Đây là các tập từ **trước** khi xem photo, chưa đảm bảo tên được chọn để tăng điểm. Không dùng nhãn để lập danh sách.

| Bằng chứng | Ext-1 | Ext-2 |
|---|---|---|
|Trùng vị trí|33,50 / 10,52 / 14,12 / 5,53|32,70 / 10,96 / 14,82 / 6,33|
|Một ô bất kỳ|235,86 / 66,14 / 85,40 / 39,40|230,37 / 67,51 / 88,02 / 42,88|
|Ô ủng hộ nhất, không xóa|217,58 / 63,24 / 82,30 / 36,75|212,91 / 64,84 / 85,88 / 39,56|
|Bỏ điều kiện 32 trên ô|2586,44 / 14,72 / 16,28 / 12,54|2721,77 / 16,20 / 17,33 / 14,84|
|Tráo vị trí xóa|13,03 / 4,66 / 6,15 / 2,58|13,07 / 4,47 / 5,85 / 2,82|
|Cùng số tên, lấy theo q|33,50 / 37,66 / 63,36 / 1,97|32,70 / 35,09 / 62,78 / 1,83|

Với tên sau hạng 512, tỷ lệ 5,53 / 6,33 vẫn cao hơn 1,97 / 1,83 của chọn theo q cùng số lượng. Độ phủ chung của chọn theo q lại cao hơn gần ba lần. Mỗi ô đã được CLIP cho tương tác với toàn hình. Việc một ô có tên không chứng minh ô ấy chứa bộ phận tương ứng. Cũng không thể suy ra 66–68% số lỗi truy hồi sửa được. Một sketch có hàng trăm tên phụ khi lấy hợp.

## Lợi ích và chi phí đo sau chấm

Trung bình theo sketch, tăng điểm cho 26,46% / 24,53% photo đúng và 5,45% / 5,34% photo sai. Tính chênh AP khi chỉ áp dụng cho photo đúng hoặc chỉ photo sai, trung bình hai thứ tự can thiệp. Nhãn chỉ dùng để phân rã. Hai phần cộng chính xác thành chênh mAP thực dù mẫu số KD phụ thuộc thứ hạng.

| Chênh mAP so P376 | Ext-1 [95%] | Ext-2 [95%] |
|---|---|---|
| Tăng ở photo đúng | +0,81 [0,63, 1,01] | +1,20 [0,79, 1,68] |
| Tăng ở photo sai | −2,40 [−2,75, −2,06] | −2,36 [−3,11, −1,68] |
| Kết quả ròng | −1,59 [−1,90, −1,30] | −1,15 [−1,68, −0,62] |

Giữ định nghĩa [nhóm 111 C](INVERSION_TERMS_RESULTS.md) trên các phân bố gốc trước khi xếp lại. Phần mất khi tên mạnh riêng phía photo **tăng** 0,76 [0,51, 1,04] / 0,27 [0,04, 0,50]. Khi tên mạnh cả hai phía tăng thêm 0,68 [0,53, 0,84] / 0,28 [0,15, 0,46]. Chỉ giữ nguyên tích cũ của các từ mạnh không bảo đảm giữ được thứ hạng.

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Hai bản|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Trùng vị trí|74,853 / 80,939 / 7,441 / 78,977|74,171 / 71,934 / 5,719 / 41,618|
|Tráo vị trí xóa|75,790 / 81,696 / 7,257 / 75,952|74,916 / 72,841 / 5,451 / 39,104|
|Cùng số tên, lấy theo q|76,444 / 82,615 / 7,053 / 74,361|75,551 / 73,383 / 5,507 / 39,018|
|Một ô bất kỳ|69,608 / 78,629 / 6,249 / 78,289|72,688 / 68,992 / 5,412 / 41,562|
|Ô ủng hộ nhất, không xóa|69,879 / 78,753 / 6,305 / 78,054|72,830 / 69,204 / 5,491 / 41,682|
|Bỏ điều kiện 32 trên ô|65,656 / 75,079 / 9,444 / 98,765|67,696 / 63,894 / 8,398 / 64,064|
|Luôn nâng trong tập đề cử|53,227 / 70,650 / 6,171 / 56,378|63,346 / 55,296 / 7,019 / 40,866|

## Kiểm tra

Qua training-free.ipynb trên A100, chạy location_grade.py sau ce_tokens.py, ce_language.py, open_encode.py và stroke_erase.py. Dùng băm đặc trưng đã lưu trên máy notebook, tương đương 235.472 / 206.995 lượt phụ xóa vùng, ngoài lượt gốc. 9 worker chấm KD-SBIR, độ lệch từng truy vấn dưới 0,000021 điểm ở 10 hàng. Tái dựng từ pixel 12 cặp mỗi split. Cả 24 cặp đều có mức tăng và thêm được đối thủ điểm cao hơn, kiểm nhân bản, đảo, thêm bớt, thay sketch cùng lô. Trên mẫu, tập tên hợp lệ trùng tuyệt đối khi dựng lại, lệch điểm tối đa dưới 6,56 × 10⁻⁷. Kiểm cộng các phần mất AP dưới 1,85 × 10⁻¹³. Giữ bản trùng và seed 42, bootstrap ghép lớp 10.000 lượt. Chưa chỉnh thử nhiều lần. Hai tập đã dùng phát triển, không mở TU-Berlin.
