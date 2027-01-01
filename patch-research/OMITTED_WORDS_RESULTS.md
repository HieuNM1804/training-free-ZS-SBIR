# Khi từ đứng đầu che mất thông tin của sketch

[Giao thức 66d53cea](OMITTED_WORDS_PROTOCOL.md) · [Mã f29b1e2a](patchstudy/omitted.py) · [Ext-1](patchstudy/omitted_1.json) · [Ext-2](patchstudy/omitted_2.json)

**Ở Ext-2, cả hai nửa đều giữ từ dẫn đầu của 100% photo lớp door. Dù vậy, bỏ các từ chưa từng dẫn đầu ở nguồn khiến AP@200 của lớp này giảm trung bình 67,21 điểm.** Khi chỉ bỏ lớp đó khỏi thống kê, chênh lệch trung bình 3,30 còn 0,25. Cạnh tranh giữa các từ phụ đáng nghiên cứu, còn kết luận tăng đồng đều trên mọi lớp sẽ gây hiểu nhầm.

## Cắt tọa độ sau khi đã tính đủ phân bố

A chứa từ từng đứng đầu ở nguồn. B gồm từ chỉ từng đứng đầu ở đích. C chứa phần còn lại. Tất cả khái niệm đứng đầu ở đây lấy sau khi gộp photo theo QG. Hai hàng dùng B là đối chứng có thông tin từ gallery đích. Đo trên hai nửa rời nhau theo [giao thức chuyển giao](LEXICAL_TRANSFER_PROTOCOL.md), mAP@all và mAP@200.

| Tọa độ | Ext-1 | Ext-2 |
|---|---:|---:|
| A | 82,53 | 74,32 |
| A + B | 82,74 | 74,19 |
| A + B và phần C từng vào hai từ đầu ở nguồn | 83,69 | 76,30 |
| A + C | 84,42 | 77,90 |
| Đầy đủ | 84,44 | 77,62 |
| Hai từ đầu ở nguồn, hợp trên mọi photo | 83,70 | 76,33 |
| Cùng số từ phổ biến sau gộp | 83,70 | 77,12 |
| Photo độc lập, hợp hai từ đầu, tính lại softmax | 81,57 | 75,22 |
| Photo độc lập, cùng số từ phổ biến, tính lại softmax | 82,79 | 75,70 |

Đóng góp trung bình hai thứ tự thêm B là +0,11 [−0,07, 0,33] và −0,21 [−0,85, 0,38]. Với C là +1,80 [−0,21, 4,28] và +3,51 [−1,17, 10,72]. Ở Ext-1, lớp tree giảm 25,92 khi chỉ giữ A, dù 99,83% photo của nó còn từ đứng đầu. Bỏ lớp này khỏi thống kê làm chênh lệch chung từ 1,91 còn 0,97. Ở chiều ngược lại, chỉ giữ A giúp window tăng 9,93 và giraffe tăng 9,66 ở Ext-2. Các lớp nêu ra được chọn sau khi đo. Không dùng định danh lớp để can thiệp.

## Tín hiệu quan sát được khi chưa biết nhãn

Xét từ có tích lớn nhất giữa điểm sketch và xác suất trung bình gallery đích. Nếu từ này thuộc C, chênh AP giữa đầy đủ và A là +10,59 và +17,59 trên 2.757/28.358 và 2.726/25.388 lượt. Nếu từ này thuộc A, chênh là +0,90 và +1,64. Mỗi sketch đóng góp một lượt ở mỗi nửa. Tính trên ảnh đúng chỉ để chẩn đoán, tỷ lệ tổng điểm còn giữ khi từ thuộc C là 23,12% và 25,83%. Đây là liên hệ quan sát, chọn thuật toán theo dấu hiệu đó vẫn cần kiểm tra riêng.

## Tái lập

Nhánh research/sketch-omitted-words, A100-SXM4-40GB qua training-free.ipynb. [Chuẩn bị như lần trước](LEXICAL_TRANSFER_RESULTS.md) và chạy omitted.py trong thư mục đầu ra, lô 512 sketch độc lập. Mỗi tên lớp ở JSON có số sketch, tỷ lệ photo thiếu từ đầu, tỷ lệ điểm còn lại trên photo đúng, chênh AP đầy đủ trừ A, đóng góp của B, của C và chênh chung khi bỏ lớp đó. Mỗi nhóm ở strata có số lượt, ba chênh AP và tỷ lệ điểm còn lại. Khoảng bootstrap 95% ghép theo lớp trên trung bình hai nửa, 10.000 lần seed 42, chưa hiệu chỉnh thử nhiều lần. Không mở TU-Berlin.
