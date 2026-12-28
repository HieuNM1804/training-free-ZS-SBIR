# P254 · Phân biệt cắt từ với chuẩn hóa lại photo

Chẩn đoán. Một từ điển Open Images 20.931, B gồm 601 tọa độ boxable trùng chính xác, U là phần bù. Mỗi phép đo riêng, không ghép nguồn. Với xác suất q và p đầy đủ, điểm dùng B không tái chuẩn hóa là tích vô hướng trên B. Điều kiện hóa sketch trên B chỉ nhân cùng hệ số dương với mọi photo nên giữ hạng ở số thực. Điều kiện hóa photo chia cho khối lượng B của từng ảnh. So sánh full, B chưa chia, B đã chia, U riêng, và chỉ chia ở sketch. Dự đoán nếu mất thông tin ngoài B là chính, giữ nguyên chuẩn hóa không cứu được phần lớn mức mất ở Ext-2. Đối chứng dùng toàn tập, nguyên ảnh và giữ bản trùng. Không xem các phép tách là phương pháp mới. Chấm thêm AP thô chỉ để đo làm tròn.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.161 | +0.000 | [+0.000, +0.000] |
| 1 | all | 77.222 | +0.000 | [+0.000, +0.000] |
| 1 | box | 69.274 | -7.948 | [-17.068, -0.737] |
| 1 | both | 73.963 | +4.689 | [+1.505, +8.683] |
| 1 | remainder | 74.501 | -2.722 | [-4.947, -0.874] |
| 1 | query | 69.322 | +0.047 | [+0.003, +0.134] |
| 2 | CLIP | 36.176 | +0.000 | [+0.000, +0.000] |
| 2 | all | 71.608 | +0.000 | [+0.000, +0.000] |
| 2 | box | 69.466 | -2.142 | [-11.210, +5.329] |
| 2 | both | 67.967 | -1.500 | [-6.829, +3.841] |
| 2 | remainder | 68.661 | -2.947 | [-4.425, -1.573] |
| 2 | query | 69.466 | +0.000 | [-0.000, +0.001] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
box so với all, both và query so với box. Cột query là đối chứng bất biến thứ hạng khi nhân hằng dương cho toàn bộ điểm của một sketch. Chi tiết theo độ phủ trong nested_effect.csv.
