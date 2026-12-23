# Đọc dấu hiệu nhận dạng theo lớp CLIP

Chẩn đoán chạy trên toàn bộ unseen của hai split Sketchy với CLIP ViT-B/32 đóng băng, seed 42 và hai T4. Tên lớp thật chỉ được dùng để chấm khả năng phân loại và xác định cặp ảnh đúng/sai sau khi có điểm. Đây là phép đo hồi cứu.

| Trạng thái CLS | Accuracy sketch Ext-1 / Ext-2 | Accuracy photo Ext-1 / Ext-2 |
|---|---:|---:|
| 10 gallery_centered | 28.57 / 25.05 | 51.90 / 52.45 |
| 11 native | 16.26 / 24.55 | 55.53 / 54.30 |
| 11 gallery_centered | 58.85 / 53.12 | 88.80 / 88.50 |
| 12 native | 82.94 / 74.81 | 94.57 / 92.06 |
| 12 gallery_centered | 80.96 / 71.26 | 94.09 / 92.60 |

Mỗi trạng thái trung gian được đọc bằng LayerNorm và projection cuối đã đóng băng. Đối chứng gallery_centered trừ trung bình CLS của gallery ở đúng lớp trước khi đọc. Phép đọc đầu ra cuối cho phép nhận dạng tốt hơn các trạng thái sớm được thử. Kết quả chưa ủng hộ việc bỏ lớp cuối để cải thiện nhận dạng.

Projection cuối chỉ được huấn luyện cho đầu ra cuối. Accuracy thấp khi áp dụng nó cho trạng thái trung gian chưa chứng minh rằng thông tin nhận dạng đã mất hoặc chưa xuất hiện ở các lớp đó. Các đếm số truy vấn đúng sớm rồi sai muộn trong tệp JSON là chẩn đoán thô. Chúng còn chịu ảnh hưởng của thiên lệch dự đoán một lớp ở các trạng thái sớm.

Bản eager đọc cùng checkpoint với bản TorchScript. Kiểm tra đầu tiên theo sai lệch từng tọa độ chạm khoảng 0,003 trên một số ảnh. Đổi kiểm tra sang cosine lớn hơn 0,999 và tiếp tục các shard còn thiếu. Các số classification cuối chênh lệch nhỏ giữa hai cách thực thi. Người dùng đã cho phép bỏ qua sai số số học nhỏ.

Giữ nhánh ở mức chẩn đoán. Chưa có thuật toán truy hồi mới hay contribution được xác nhận từ phép đọc này.

[Mã ghi trạng thái](encode.py) · [Mã chẩn đoán](study.py) · [Đối chứng trừ trung bình](centered.py) · [Dữ liệu và log đầy đủ](full-audit.zip)
