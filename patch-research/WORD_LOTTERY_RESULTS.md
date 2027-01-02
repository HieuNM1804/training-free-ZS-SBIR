# Bốn bản làm tăng AP của điểm tổng ngay khi AP kỳ vọng của từng từ không tăng

[Thiết kế 62ca1ef8](WORD_LOTTERY_PROTOCOL.md) · [Chấm A100 9b2c5866](patchstudy/word_lottery.py) · [Đọc ID](patchstudy/word_lottery_terms.py) · [Ext-1](patchstudy/word_lottery_1.json) · [Ext-2](patchstudy/word_lottery_2.json)

**Chuyển trọng tâm từ chọn một từ sang cách nhiều từ cùng ảnh hưởng đến một cặp ảnh.** Với bốn bản so với P376, thay đổi AP nếu buộc rút một từ là −0,64 [−1,40, 0,15] / −0,02 [−0,86, 0,86] điểm. AP của điểm tổng lại tăng +2,18 [1,12, 3,53] / +3,58 [1,85, 5,44]. Chênh giữa hai thay đổi là +2,81 [2,01, 3,89] / +3,60 [2,24, 4,97]. Trên cả hai split, chênh này lớn hơn hiệu ứng chọn từ đơn. Không bác bỏ khả năng có bộ chọn tốt hơn lấy mẫu theo xác suất của CLIP.

## Phép phân rã

Mọi phân bố đều sinh từ một sketch, ký hiệu x. Dùng B với 32.875 từ bên photo. Điểm thật của một cặp là x·p, lấy AP sau khi sắp xếp, gọi là A. Gọi L là kỳ vọng AP nếu buộc rút một từ w theo x và xếp tất cả ảnh theo xác suất riêng p[w]. Tính L chính xác bằng tổng có trọng số của AP từng từ, không mô phỏng. Đặt R=A−L. R là hiệu giữa hai thứ tự lấy trung bình và xếp hạng. Nó có thể phản ánh việc cộng nhiều tín hiệu yếu, giảm tác động của từ gây nhầm, hoặc chỉ do tính phi tuyến và điểm nền thấp của phép rút một từ. Chưa có cơ sở gọi R là tương tác ngữ nghĩa. Không có bảng AP nào được đưa trở lại chấm cặp.

| Điều kiện | Ext-1 A / L / R | Ext-2 A / L / R |
|---|---|---|
|Gốc|76,442 / 27,760 / 48,682|75,322 / 27,403 / 47,919|
|Gốc và tô|77,861 / 27,153 / 50,708|78,098 / 27,331 / 50,767|
|Gốc và lật|77,370 / 27,723 / 49,647|76,254 / 27,466 / 48,787|
|Bốn bản|78,619 / 27,124 / 51,495|78,900 / 27,380 / 51,520|

Trong 25 / 21 lớp, chỉ 6 / 11 lớp có ΔL dương. Chênh ΔL−ΔR bằng −3,45 [−4,74, −2,28] / −3,62 [−5,04, −2,20]. Với chỉ thêm bản tô, ΔL −0,61 [−1,40, 0,18] / −0,07 [−0,94, 0,84]. Với chỉ thêm bản lật, ΔL −0,04 [−0,13, 0,06] / +0,06 [−0,01, 0,15]. Tỷ lệ lớp và kỳ vọng AP sử dụng trọng số khác nhau.

## Từ nào được tăng xác suất?

| Vị trí ở bốn bản | Ext-1 tăng % / giảm % / đóng góp ΔL | Ext-2 tăng % / giảm % / đóng góp ΔL |
|---|---|---|
|Trong 32 đầu của gốc|3,294 / 6,193 / -1,448|3,642 / 6,448 / -1,120|
|Vào 32 ở một bản khác, ban đầu nằm ngoài|2,306 / 0,068 / 0,701|2,484 / 0,075 / 0,910|
|Ở ngoài 32 trên mọi bản|11,082 / 10,421 / 0,111|11,313 / 10,916 / 0,188|
|Tất cả|16,682 / 16,682 / -0,636|17,439 / 17,439 / -0,023|
|Riêng đúng tên đích, có thể giao các hàng trên|0,527 / 0,924 / -0,387|0,362 / 0,673 / -0,312|

Tính theo lượng xác suất được chuyển, AP trung bình của từ được tăng là 24,55 / 28,50 và từ bị giảm là 28,36 / 28,63. Các từ ban đầu không nằm trong 32 rồi mới vào đóng góp +0,70 [0,57, 0,85] / +0,91 [0,75, 1,06] vào ΔL. Loại thêm ID tên lớp khỏi phần này vẫn còn +0,67 [0,54, 0,82] / +0,87 [0,73, 1,02]. Dù chênh dương, chi phí tại các từ ban đầu trong 32 lớn hơn. [Thử tên trước](NAME_REMOVAL_RESULTS.md) tác động trực tiếp lên A, vì vậy không dùng thay số ở đây.

| Lớp minh họa | Từ đóng góp dương nổi bật cho ΔL | Từ đóng góp âm | ΔL | ΔA |
|---|---|---|---:|---:|
|ray|stingray, manatee|pear|+1,86|+15,57|
|tank|panzer, tog|abrams|+2,57|+6,30|
|butterfly|moths, moth|butterfly|−0,005|+5,16|
|harp|radiator, accordion|harp|−2,82|−2,14|
|mouse|rat, mouse|hamster|+4,92|+12,38|
|songbird|crow, robin|bird|+0,82|+9,36|
|bat|bat, bats|hanging|+1,09|+12,44|

Đây là ví dụ chọn sau chấm. Đóng góp dương được tính từ phần tăng xác suất nhân với AP nếu dùng riêng từ đó, trung bình trên lớp. Từ có thể đưa lên cả photo sai hoặc đơn giản trùng hợp với tập lớp đang xét. Không diễn giải các từ trên là mô tả chuẩn hoặc là nguyên nhân mức tăng ΔA.

## Kiểm chứng

| Cách chấm | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Gốc và lật|77,370 / 83,324 / 6,735 / 69,956|76,254 / 74,283 / 4,845 / 36,109|
|Bốn bản|78,619 / 85,054 / 5,600 / 56,687|78,900 / 76,858 / 4,553 / 32,622|

A100 qua training-free.ipynb, chạy `python -u ../patchstudy/word_lottery.py` sau [phép bỏ tên](NAME_REMOVAL_RESULTS.md), dùng cùng cache và cùng kiểm tra từ pixel cho đúng năm điểm trên. Sau khi lấy JSON về, chạy `python -B patchstudy/word_lottery_terms.py` với bộ tách từ CLIP để đọc các ID. Không dùng ảnh khác trong cặp. So với số đã lưu, sáu chỉ số sai khác dưới 10⁻⁷. Chạy lại KD-SBIR trên mọi sketch, 5 tiến trình, sai số dưới 0,000021 điểm. Trên 64 hàng từ cách đều, chấm KD riêng mọi lớp bằng 8 worker, 1.600 / 1.344 kiểm tra, trong đó 532 trường hợp trắng ở Ext-2, sai số dưới 0,000007 điểm. Phá hòa và bootstrap ghép 10.000 lần theo lớp, seed 42. Cả hai tập dùng phát triển, không mở TU-Berlin.
