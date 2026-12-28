# P456 · Từ lặp lại qua các lần ngắt có giúp truy hồi?

Dùng bảng đã chấm của P302 và P350. Mẫu 40 sketch/lớp, trung bình hai nửa gallery. Chọn từ trong cùng sketch, giữ nguyên các bản trùng. Bootstrap ghép cụm lớp 10.000 lượt, seed 42. Các điểm bên dưới chỉ dùng cho chẩn đoán.

|Trong nhóm trượt tên ở cả bốn top 32|Ext-1|Ext-2|
|---|---:|---:|
|Số sketch|223|248|
|Từ lặp trừ từ đơn, cùng hạng tốt nhất, bỏ tên thật|+2,62 [1,44, 3,86]|+5,55 [2,67, 8,60]|
|Sau khi trừ AP trung bình các lớp khác|+2,56 [1,38, 3,81]|+5,97 [2,95, 9,16]|
|DD|30,69|41,00|
|Chọn từ mới lặp nhiều nhất, cho phép tên thật|13,39|21,04|
|Chênh so DD|−17,30 [−22,52, −12,06]|−19,97 [−30,12, −10,86]|

Loại cách chọn một từ bằng tần suất. Trên mẫu đủ lớp, AP còn 28,04 / 27,78 so DD 76,45 / 73,71. Nếu dùng đáp án để chọn giữ DD hoặc dùng từ này, tối đa 77,58 / 75,85 trên phép chấm này. Không kết luận về trần của các cơ chế khác. Số lần lặp có liên hệ với AP nhưng chưa kiểm soát được biên logit, thiên lệch riêng của từ hay sự phụ thuộc giữa các lần ngắt.

Chạy report.py, choice.py và verify.py. Đã đối chiếu bằng cách đếm độc lập cho từng sketch. [Ghép hạng](results.csv) · [Chọn từ](choice.csv) · [Kế hoạch](plan.md) · [Phân tích tiếp](choice-plan.md).

## Cùng từ và cùng hạng tốt nhất ở hai sketch khác lớp

Chỉ xét nhóm trượt 32, bỏ tên thật của cả hai. Cùng một từ mới ngoài danh sách DD đạt cùng hạng tốt nhất qua 22 lần ngắt ở i và j. So AP của nó cho lớp i khi xuất hiện nhiều lần ở i với AP cho lớp j khi xuất hiện một lần ở j. Trung bình hai nửa P302. Bootstrap theo cả hai đầu lớp, 10.000 lượt, seed 42. Mỗi cặp và từ hợp lệ một phiếu.

|Đối chứng|Ext-1|Ext-2|
|---|---:|---:|
|Số cặp và từ hợp lệ|11.555|11.587|
|Số từ riêng|1.782|1.894|
|Chênh AP|+1,96 [0,90, 3,17]|+3,68 [1,83, 5,86]|
|Trừ AP trung bình từ điển theo lớp|+1,88 [0,81, 3,03]|+3,44 [1,77, 5,55]|
|Mỗi từ một phiếu|+2,07|+4,15|

Khi bỏ lần lượt một lớp, chênh nhỏ nhất còn +1,69 / +2,86. Đếm lại bằng bảng tần suất theo lớp và từ khớp cả hai số cặp và hai cách lấy trung bình tới 1e-9. Ở nhóm sâu sau 512, khoảng tin cậy Ext-1 còn chứa 0. Chưa kiểm soát hạng từ ban đầu ngoài top 32. [Thiết kế](word-plan.md) · [Bảng](word.csv) · [Mã](word.py).

## Độ phủ của tên thật qua 22 lần ngắt

Giao nhóm chính P448 với mẫu P350, giữ gallery đầy đủ. Chỉ cộng lượng d = max(q) lên tên thật khi có lợi cho AP theo P448, giữ nguyên DD ở mọi ca khác. Đây là trần có nhãn cho riêng phép sửa này. Thứ hạng P289 và P376 dùng mã khác cho từ vắng mặt, lần lượt −1 và 0. Có 54 / 74 sai khác hạng khi có tên, không có ca đổi nhóm ở các ngưỡng 1, 32, 512 trên toàn bộ hai split. Dùng P376 làm chuẩn.

|Hậu kiểm trên mẫu 40 sketch/lớp|Ext-1|Ext-2|
|---|---:|---:|
|Số sketch thuộc nhóm P448|104|89|
|Đưa tên vào 32 ít nhất một lần|41|22|
|Đưa tên vào 32 ít nhất hai lần|20|8|
|Trần mAP nếu chỉ sửa tên xuất hiện ít nhất một lần|78,704|76,428|
|Trần mAP nếu chỉ sửa tên xuất hiện ít nhất hai lần|77,395|75,163|
|Tỷ trọng lợi ích giả định ngoài cả 22 danh sách|64,84%|76,70%|

Xét riêng nhóm mà cả bốn cách đọc P376 xếp tên sau 512, có đến 52/68 và 50/58 ca tên không xuất hiện trong 22 danh sách. Tính lại bằng cách dò từng sketch, khớp đủ các số đếm và chênh AP tới 1e-9. Không diễn giải thành trần cho các cơ chế sửa nhiều từ hay thay đổi biểu diễn. [Mã](coverage.py) · [Chi tiết](coverage.csv).

## Ghép theo hạng gốc của cùng tên lớp

Dùng P351 để kiểm tra gần đúng vai trò của thứ hạng trước can thiệp. Với tên lớp của i, ghép mọi sketch j khác lớp nếu cùng tên đó cũng ngoài 32 và tỷ số giữa hạng lớn hơn với hạng nhỏ hơn không quá 1,05. Ghép 3.301 / 2.543 cặp, 155 / 196 sketch neo. Dùng bất đẳng thức số nguyên để giữ cả trường hợp đúng ranh giới, khác một neo Ext-1 so với so log của P351. Bootstrap theo lớp ở cả hai đầu cặp, cùng trọng số cho mỗi lớp ở hai vai trò, 10.000 lượt, seed 42.

Khi mỗi cặp một phiếu, tên thật có xác suất xuất hiện ít nhất hai lần trong 22 danh sách cao hơn tên đó ở đối chứng +0,91 [−0,45, 4,17] / +0,90 [−1,37, 4,91] điểm phần trăm. Khi đòi cả hai đã từng vào danh sách thì chỉ còn 38 / 72 cặp. Ước lượng ở nhóm này rất bất định. Không thể thay kết luận về AP của từ bất kỳ bằng kiểm tra riêng tên lớp này, hai thống kê đo hai đại lượng khác nhau. [Mã](rankmatch.py) · [Bảng](rankmatch.csv).

## Sau khi kiểm soát cả hạng DD và hạng tốt nhất

Đã khôi phục đúng tất cả 23 × 32 ID từ mỗi sketch ở P350. So cùng từ mới, cùng hạng tốt nhất, hai lớp khác nhau và tỷ số hạng DD tối đa 1,05. Đơn vị là điểm AP của một từ trên hai nửa gallery P302. Ghép cùng từ không tương đương so sánh các cách đọc trên một sketch.

|Nhóm trượt 32 ở cả bốn cách đọc|Ext-1|Ext-2|
|---|---:|---:|
|Cặp trước và sau ghép hạng DD|11.555 → 216|11.587 → 285|
|Chênh AP từ lặp so với một lần sau ghép|+1,18 [−1,31, 5,33]|+3,19 [−1,38, 10,17]|
|Cặp khi thêm khoảng cách logit|25|31|
|Trên mọi sketch, sau ghép hạng DD|+0,18 [−0,45, 0,87]|+0,57 [−1,17, 2,43]|

Không đủ bằng chứng tần suất cho biết thêm điều gì ngoài hạng. Việc giảm số cặp cũng làm giảm độ chính xác, không kết luận tác dụng bằng 0. Khi ghép thêm khoảng logit, không đạt số lượng tối thiểu đã định. [Kế hoạch](rank-plan.md) · [Bảng](conditioned.csv). Chạy launch_rank.py, fetch_rank.py, conditioned.py sau P350 và P351.

So hai danh sách dài bằng nhau cho từng sketch, một bên là hợp 23 top 32, bên kia lấy đúng số từ đó từ DD. Trong số 268 / 305 sketch có tên thuộc từ điển nhưng nằm ngoài top 32 của DD, danh sách hợp bắt được 140 / 122 tên so với 123 / 135 của DD. Chênh +6,34 [−0,37, 13,91] / −4,26 [−15,95, 7,38] điểm phần trăm. Không có lợi thế nhất quán khi cho cùng ngân sách ứng viên. Chạy [budget.py](budget.py) cho [bảng](budget.csv). Cột projected là hậu kiểm có đáp án trên mẫu, chỉ cho phép sửa nhóm P448 khi tên có trong danh sách và có lợi, giữ DD ở phần còn lại.
