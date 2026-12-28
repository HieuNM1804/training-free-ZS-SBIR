# P565 · Phần điểm do hai phía cùng tăng xác suất tên thật

Chỉ chẩn đoán có nhãn, không phải kết quả truy hồi hợp lệ. Tái lập [P564](../P564/README.md) với 5 seed 42–46, 14.179 / 12.694 sketch. Với từng cặp, từ điểm sau khi hoán đổi, trừ đúng tích hai mức tăng dương của xác suất tên thật khi tọa độ tên trùng nhau. Các thay đổi khác được giữ nguyên. Điểm AP của nhánh chưa trừ khớp P288 ở từng truy vấn và từng seed.

| Chênh mAP | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| Giảm khi bỏ tích hai mức tăng | 3,03 [1,97, 4,31] | 2,22 [0,51, 5,10] |
| Tương tác trước khi bỏ | +2,48 [1,45, 3,74] | +1,41 [−0,36, 4,22] |
| Tương tác sau khi bỏ | −0,55 [−0,73, −0,40] | −0,81 [−1,64, −0,17] |

Tương tác bằng AP sửa cả hai trừ AP chỉ sửa sketch trừ AP chỉ sửa photo cộng AP DD. Lấy trung bình qua seed ở từng truy vấn rồi bootstrap ghép cụm lớp 10.000 lượt, seed 42. Đây là can thiệp vào điểm của cặp có cùng tên lớp thật. Nó đo độ nhạy của phép thử có nhãn với tích này. Không suy ra sửa cả hai encoder làm hại hoặc đưa tên đúng lên top 5 là cần thiết khi suy luận.

Chạy run.py launch và run.py check sau khi tạo cache P308 trên Kaggle. Với kết quả P288 và hai tệp terms, chạy report.py để tạo [bảng](effects.csv).
