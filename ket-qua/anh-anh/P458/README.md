# P458 · Từ gần nghĩa có nhận ra đúng sketch khi tên đã rơi sau hạng 512?

**Loại.** Đã xét 14.179 / 12.694 sketch, có 13.105 / 11.064 sketch có tên trong từ điển. Trên mỗi sketch so điểm của tên đúng với 16 từ liền trước và 16 từ liền sau nó trong danh sách DD. Đối chứng dùng chính từ đó ở sketch khác lớp, hạng DD trong tỷ số 1,05. Nhãn chỉ phục vụ hậu kiểm.

|Hạng trên 512|Ext-1|Ext-2|
|---|---:|---:|
|Ghép được|1.918 / 1.929|2.357 / 2.369|
|Tỷ lệ thắng theo hướng vuông góc|40,98%|46,90%|
|Trên sketch khác lớp|39,65%|41,49%|
|Chênh điểm phần trăm, CI 95%|+1,33 [−3,59, 6,51]|+5,41 [−3,20, 13,43]|
|Tên vào 32 theo hướng đó|0,26%|0,64%|

Khi tên đứng hạng 33–512, trung bình logit thô của các láng giềng thắng 61,87% / 74,56%. Cùng tên trên sketch khác lớp đã đạt 62,81% / 73,90%. Đánh giá không đối chứng dễ quy lợi thế của một từ cho khả năng nhận biết bản vẽ. Kết quả chỉ loại cách khai thác này. Không có phép đo mAP mới.

Hash danh sách láng giềng giống nhau. P308 so P376 có 54 / 74 tên lệch tối đa 1 / 2 hạng, không có tên nào đổi nhóm 32 hay 512. Script analysis.py dừng ở kiểm tra khớp tuyệt đối. check.py kiểm tra hai biên, báo kết quả toàn bộ và thêm nhóm khớp hạng. Chỉ lấy nhóm khớp còn +1,29 / +5,53 điểm phần trăm, cả hai CI chứa 0. Khi bỏ pilot P350 còn +1,29 / +5,31. Chưa xác định nguồn sai khác số học. Bootstrap 10.000 lần trên lớp đích, giữ đối chứng đã ghép. Cột top32 luôn đo hướng vuông góc kể cả dòng raw.

Chạy launch.py, fetch.py và check.py sau khi có P308, P350, P376. [Thiết kế](plan.md) · [Bảng đầy đủ](test.csv).

## Dư địa truy hồi khi dùng đáp án

Hậu kiểm [impact.py](impact.py) dùng đúng can thiệp P448. Chỉ xét 1.463 / 1.449 sketch ở nhóm chính P448, giữ DD ở mọi sketch còn lại. Cho biết lớp đúng và khi nào sửa có lợi. Nếu chỉ được thêm tên nằm trong 32 từ do P458 đề cử, có 5 / 7 tên đáp ứng, tương ứng +0,0047 / +0,0247 điểm mAP toàn tập. Trong nhóm ngoài hạng 512 ở cả bốn cách đọc P376, chỉ thêm được 1 / 4 tên.

Kể cả được dùng thêm mọi tên trong 512 từ đầu ở một trong bốn cách đọc P376, điểm giả định là 78,467 / 77,461. Vẫn cần ít nhất 235 / 324 ca bổ sung trong nhóm, giả sử chọn đúng các ca có mức cải thiện AP lớn nhất. Đây là giới hạn có điều kiện với đúng phép tăng một từ P448. Không dùng nhãn khi suy luận, không xem điểm trên là kết quả hợp lệ. [Bảng](impact.csv).
