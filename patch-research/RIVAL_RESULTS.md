# Phân biệt các ảnh cạnh tranh bằng patch sketch

[Giao thức trước khi chạy](RIVAL_PROTOCOL.md) ở `0e288d95`. Sử dụng duy nhất OpenAI CLIP ViT-B/32 gốc, kết hợp encoder ảnh và từ của cùng checkpoint trong QG. Mỗi lần một sketch. Hai split đều đã được khảo sát, đánh giá là thăm dò.

## Dư địa của cặp

Gốc là QG. Cột lý tưởng dùng nhãn chọn mọi cặp đưa thêm một ảnh đúng vào top K. Đây là phép đo chẩn đoán. Ở Ext-1, mỗi lần đưa ảnh đúng lên trên ảnh sai không giảm AP và các cặp rời nhau nên đây là trần AP cho các cặp đã cho. Ext-2 chia AP@K cho số hit tìm được trong K. Việc thêm hit có thể làm giảm AP@K. Cột lý tưởng chỉ tối đa số hit trên Ext-2.

| Split | Gallery | Cặp | Sửa được | Có thể làm sai | Gốc | Lý tưởng | Đổi hết |
|---|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | Đủ | 1905807 | 109482 | 647882 | 84.047 | 84.950 | 74.566 |
| Ext-1 | A → B | 956733 | 53055 | 317668 | 84.099 | 84.962 | 74.805 |
| Ext-1 | B → A | 932407 | 53638 | 325217 | 83.854 | 84.733 | 74.267 |
| Ext-2 | Đủ | 1528472 | 126331 | 491143 | 77.655 | 82.237 | 64.870 |
| Ext-2 | A → B | 748691 | 59728 | 235069 | 77.791 | 82.111 | 65.576 |
| Ext-2 | B → A | 743233 | 57550 | 247526 | 77.485 | 81.723 | 64.074 |

Mốc +1 cho Ext-1 vượt trần +0,903 của tập cặp này. Mức mất tối đa tính theo số ảnh đúng vào top 200 lớn hơn số có thể sửa khoảng 5,9 lần và 3,9 lần. Không điều chỉnh cách tạo cặp sau khi thấy trần. Thí nghiệm tiếp theo kiểm định giá trị đọc đúng vị trí patch trong các cặp có sẵn.

[Mã](patchstudy/ce_rivals.py) · [Ext-1](patchstudy/ce_rivals_1.json) · [Ext-2](patchstudy/ce_rivals_2.json)

## Can thiệp ở lần đọc cuối

Giữ 11 block đầu. Từ một sketch, tính 49 trường hợp bỏ một key/value khỏi lần đọc cuối của CLS và một trường hợp gốc. Mỗi head được chuẩn hóa lại trên các vị trí còn lại. Cách tính này giữ thông tin của vị trí đã đi qua các block trước. Không diễn giải là xóa một nét bút.

Đã đối chiếu kết quả không can thiệp trên toàn bộ 26.873 sketch, sai lệch tuyệt đối lớn nhất theo tọa độ dưới 2,4 × 10⁻⁷. Kiểm tra thêm ba sketch trên mỗi split, từng trường hợp bỏ các vị trí 0, 18, 24, 48 và giữ nguyên. So với chạy attention trực tiếp sau khi bỏ key/value tương ứng, sai lệch tối đa dưới 1,2 × 10⁻⁷. Tổng cộng 1.316.777 biểu diễn bỏ một vị trí. [Mã](patchstudy/ce_retract.py) · [Ext-1](patchstudy/ce_retract_1.json) · [Ext-2](patchstudy/ce_retract_2.json)

Lần thử đầu dùng lô 96 cho bước xếp hạng, có 1.905.809 cặp Ext-1 thay vì 1.905.807 như lô 128 của giai đoạn 1. Dừng ở kiểm tra số lượng và không dùng đầu ra đó để chấm. Bản chạy chính dùng lô 128, giữ thứ tự ảnh và kiểm tra lại số cặp từng truy vấn. Gộp các truy vấn theo hàng khi nhân ma trận để tiết kiệm tài nguyên, không chia sẻ bằng chứng giữa sketch.
