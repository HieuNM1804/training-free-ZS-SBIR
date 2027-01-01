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
