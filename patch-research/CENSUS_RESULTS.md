# Bốn byte cho mỗi photo và giá trị của các từ chưa từng thắng

[Giao thức 652d910c](CENSUS_PROTOCOL.md) · [Mã 7b62f1c7](patchstudy/census.py) · [Ext-1](patchstudy/census_1.json) · [Ext-2](patchstudy/census_2.json)

**Chỉ 94 và 56 từ từng đứng đầu sau khi gộp bằng chứng từ 200 ảnh lân cận.** Nếu chỉ tính tích vô hướng trên những từ đó, điểm thay đổi −0,33 và −0,10 so với QG đầy đủ. Trước khi gộp, có tới 2.153 và 1.510 từ từng dẫn đầu. Chọn từ phổ biến theo xác suất trung bình toàn gallery cũng rất mạnh. Chưa có cơ sở nhận công cho cách chọn danh mục theo hạng tốt nhất.

| Tọa độ dùng khi chấm điểm | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| QG đủ 32.875 từ | 84,05 | 77,65 |
| Các từ từng dẫn đầu trước khi gộp | 84,17 | 77,71 |
| Các từ từng dẫn đầu sau khi gộp | 83,72 | 77,55 |
| Như trên, chuẩn hóa lại photo | 83,51 | 76,63 |
| Cùng số lượng từ phổ biến | 83,32 | 77,76 |
| 256 từ theo hạng tốt nhất | 84,04 | 77,79 |
| 256 từ phổ biến | 84,22 | 77,49 |
| Từ thứ nhất cùng trọng số float16 | 77,47 | 76,44 |
| Hai từ cao nhất, trọng số float32 | 80,22 | 78,32 |
| Hai từ có trọng số, 4 byte | 80,10 | 78,21 |
| Như trên, từ điển theo độ phổ biến | 80,04 | 78,21 |
| Hai từ, trọng số bằng nhau | 77,31 | 72,50 |
| Ba từ và một trọng số tổng | 77,06 | 76,60 |

Hai ID uint8 và hai trọng số log uint8 giữ đúng cặp ID gốc của 17.100 và 12.552 photo. Có 169 và 93 từ khác nhau trong các cặp. Trung bình mỗi cặp mang 67,73% và 73,01% khối lượng của photo. Toàn bộ từ từng đứng đầu mang 75,72% và 79,21%. Mức tăng so với một từ kèm trọng số là +2,63 [1,29, 4,08] và +1,77 [0,14, 3,60]. So với hai từ từ bảng phổ biến, mức chênh là +0,064 [−0,046, 0,244] và −0,007 [−0,016, −0,001]. So với QG đầy đủ, chênh −3,94 [−6,44, −1,62] và +0,55 [−1,83, 2,89]. Ext-2 dùng AP@200, không suy ra hai cách cho thứ tự tương đương.

**Phạm vi nén.** Mã và 256 ID từ gốc uint16 cần 68.912 và 50.720 byte. Chưa tính 256 vector từ 512 chiều (524.288 byte nếu cache float32), ID ảnh, bộ mã hóa và bộ nhớ dựng chỉ mục. Mã dùng ép kiểu uint8 thật. Thử nghiệm vẫn tính phân bố đầy đủ trước khi cắt. Với sketch, mẫu số softmax là hằng số dương chung cho toàn gallery nên có thể bỏ khi xếp hạng trong số học chính xác. Với photo, cắt trước khi tính phân bố có thể thay đổi độ tin cậy từng ảnh và cả kết quả gộp. Bảng trên chưa kiểm tra điều đó.

## Tái lập

Nhánh research/sketch-code-census, A100-SXM4-40GB qua training-free.ipynb. [Chuẩn bị dữ liệu và hai nhánh của CLIP](WORD_GEOMETRY_RESULTS.md), dùng [hàm gộp và chấm](patchstudy/two_word.py), chạy census.py trong cùng thư mục đầu ra. Lô 512 sketch độc lập, phá hòa bằng thứ tự gallery đảo trước khi xếp ổn định với seed 42. Khoảng 95% bootstrap ghép theo lớp, 10.000 lượt seed 42. Chưa hiệu chỉnh nhiều so sánh. Hai split Sketchy đã được dùng để phát triển. Chưa mở TU-Berlin.
