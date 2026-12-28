# P280. Mất phần từ ngoài top 32 ở phía nào gây lỗi?

Chỉ dùng để chẩn đoán. Mỗi hàng sử dụng cùng 40 sketch mỗi lớp, toàn bộ gallery và mẫu số softmax gốc trừ khi ghi rõ. CI ghép theo lớp, 10.000 lần. Số dương là lợi ích khi khôi phục những từ xếp thấp.

|Phép đo|Ext-1|Ext-2|
|---|---|---|
|Khôi phục phía sketch|+2,387 [1,477 đến 3,294]|+3,042 [1,473 đến 4,746]|
|Khôi phục phía photo|+1,675 [0,831 đến 2,677]|−0,262 [−0,569 đến 0,075]|
|Khôi phục đồng thời|+5,362 [4,149 đến 6,583]|+2,744 [1,187 đến 4,410]|
|Tương tác AP|−1,300 [−1,953 đến −0,690]|+0,036 [−0,330 đến 0,409]|

Tín hiệu sketch vẫn giúp khi chặn hiệu ứng mẫu số. Với photo, chuẩn hóa lại phục hồi 1,479 điểm ở Ext-1 nhưng làm mất 1,246 điểm ở Ext-2 (CI qua 0). Không diễn giải tương tác AP là lượng từ đồng thời yếu vì thứ hạng và AP đều phi tuyến. Hai split khác cả danh mục lẫn điểm cắt, chưa thể quy khác biệt cho miền.

[Bảng số](scores.csv) và [đối chứng](interaction.csv).
