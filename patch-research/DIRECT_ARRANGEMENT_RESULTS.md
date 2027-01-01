# Nét trong ô và bố cục đều cần cho nhận dạng

[Giao thức 0de5eb9b](DIRECT_ARRANGEMENT_PROTOCOL.md) · [Mã hóa d24c1128](patchstudy/arrange_encode.py) · [Chấm 19038504](patchstudy/arrange_grade.py) · [Đặc trưng 1](patchstudy/arrange_encode_1.json) · [Đặc trưng 2](patchstudy/arrange_encode_2.json) · [Điểm 1](patchstudy/arrange_grade_1.json) · [Điểm 2](patchstudy/arrange_grade_2.json)

**Bỏ tương tác giữa chi tiết nội bộ và bố trí làm mất 55,32 [47,63, 62,85] và 49,76 [40,79, 58,77] điểm.** Phần tương tác dùng riêng vẫn kém P376. Tác động lớn khi xóa khỏi biểu diễn không chứng minh có thể tăng điểm bằng cách khuếch đại nó.

| Vector sketch so với cùng photo B | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| P376 gốc | 76,44 | 75,32 |
| Có nét, vị trí trung bình | 19,94 | 23,99 |
| Giữ lượng mực mỗi ô và bố trí | 7,54 | 7,96 |
| Lượng mực từng ô, vị trí trung bình | 6,31 | 6,04 |
| Chỉ tương tác I | 63,56 | 62,37 |
| Chỉ I chuẩn hóa | 63,65 | 62,12 |
| Phần còn lại Q − I | 21,12 | 25,56 |
| Phần còn lại chuẩn hóa | 21,11 | 25,58 |
| Trừ phản chiếu của I qua trục Q | 69,02 | 67,03 |

Tỷ lệ ủng hộ ảnh đúng của hiệu log điểm khi bỏ I là 54,86 [49,84, 59,77] và 53,22 [46,41, 61,39] trên các cặp có cùng từ dẫn đầu và chênh log điểm tối đa 0,01 trong tám biên đầu tiên của P376. Khoảng chứa 50 ở cả hai split. So với đầu vào chỉ giữ lượng mực mỗi ô và vị trí trung bình, hiệu log điểm đạt 58,86 [49,23, 66,63] và 61,06 [51,86, 70,87]. Trên mọi cặp trong tám biên đầu, chỉ còn 51,96 và 53,45%. Tín hiệu có thể phụ thuộc việc chọn cặp. Kiểm tra bằng toàn bộ thứ hạng trước khi suy ra ích lợi của đối chứng này. Dừng can thiệp trực tiếp bằng phần I.

## Kiểm tra

Nhánh research/direct-sketch-arrangement qua training-free.ipynb trên A100-SXM4-40GB. Chạy arrange_encode.py với 10 worker đọc ảnh và lô 128, sau đó arrange_grade.py trong cùng thư mục như [giao thức trực tiếp](DIRECT_GAP_RESULTS.md). Tổng thời gian trong hai lượt mã hóa 30,30 và 27,77 giây, không gồm nạp checkpoint. Sai số tối đa tái hiện Q trên 26.873 sketch dưới 1,54 × 10⁻⁶. Kiểm tra mẫu với conv1 trên các ô thay bằng màu trung bình sai khác dưới 6 × 10⁻⁵. Đảo ô khi vị trí bằng nhau sai khác dưới 10⁻⁶. Các đặc trưng phản thực có thể ngoài phân bố. Có thể có sai khác số học nhỏ về tập cặp sát điểm so với [đợt đặc trưng lưu](DIRECT_WORD_MATCHES_RESULTS.md). Phá hòa và bootstrap ghép theo lớp 10.000 lượt seed 42, chưa hiệu chỉnh nhiều phép thử. Không dùng TU-Berlin.
