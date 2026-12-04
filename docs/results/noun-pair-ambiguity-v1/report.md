# Khi nào hai sketch cần chọn hai từ khác nhau trong cùng một cặp?

Với mỗi sketch, lấy 28 cặp trong top‑8 của baseline. Từ được xem là hữu ích hơn trong một cặp nếu embedding của nó xếp ảnh đúng lớp cao hơn theo AP chính thức. Chỉ dùng nhãn sau khi tính điểm noun từ sketch. Cân mỗi cặp theo chênh lệch AP và chuẩn hóa tổng trọng số trong từng query về một.

| Split | Query có chênh AP | Cặp từ có đổi chiều | AUC trong cùng cặp (%) | Trọng số có lớp khác (%) | Đồng thuận khi học ưu tiên từ lớp khác (%) | Đồng thuận của sketch trên cùng các cặp (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sketchy-Ext-1 | 14,179 | 8,695 | 69.99 | 80.63 | 40.67 | 69.67 |
| Sketchy-Ext-2 | 12,688 | 7,590 | 69.53 | 86.25 | 19.69 | 65.07 |
| TU-Berlin-Ext | 2,130 | 2,113 | 72.58 | 58.76 | 49.40 | 73.55 |

AUC so hai sketch có cùng cặp danh từ nhưng cần hai lựa chọn trái nhau. Nó đo khả năng margin CLIP xếp hai sketch đúng thứ tự ngay cả khi có một độ lệch cố định cho cặp. Mỗi cặp được cân theo tổng trọng số ở chiều ít gặp hơn. Sáu query Sketchy-Ext-2 cho AP giống nhau ở cả tám từ, vì vậy chúng có trọng số bằng không.

Phép bỏ toàn bộ lớp của query đo khả năng chuyển giao của một lựa chọn cố định theo cặp từ. Nó chỉ áp dụng khi còn ít nhất một lớp khác chứa cùng cặp. Trên phần dữ liệu đó, ưu tiên đo từ lớp khác thấp hơn điểm dựa trên chính sketch ở cả ba split. Việc chọn noun cần xét ngữ cảnh riêng của sketch. Các số trong bảng là chẩn đoán theo cặp. [Dữ liệu theo cặp](measurements.json) · [Kiểm tra bỏ lớp](cross-class.json) · [Giao thức](../../../experiments/noun_pair_ambiguity/protocol.md)
