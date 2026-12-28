# P255 · Quyết định bằng xác suất trùng từ

P254 trên Ext-2 tăng 5,52 điểm khi chỉ giữ 601 tọa độ ở 14 lớp có tên nhưng mất 17,45 ở 7 lớp khác. Không được biết lớp khi truy hồi. Giữ đầy đủ xác suất photo trong cùng một từ điển Open Images, quan sát xác suất hai lần đọc độc lập từ phân bố tên của cùng sketch trùng nhau. Nếu đa số khối lượng trùng nằm trong tập 601 tọa độ boxable, giới hạn biểu diễn sketch trên tập đó. Nếu không, dùng toàn bộ. Đây là phép chọn hỗ trợ trên một vector chứ không cộng hai bảng điểm. Chưa khẳng định tính mới. Không dùng các thống kê theo lớp trong mã truy hồi.

So với toàn bộ, luôn giới hạn, tráo tập tọa độ và xét xác suất bậc một. Pilot 40 sketch mỗi lớp, toàn bộ gallery. Bác bỏ khi dưới +1,5 ở một split hoặc không vượt tráo theo bootstrap lớp. Kiểm tra giả thuyết có giảm hại lớp thiếu tên. Chuẩn hóa ảnh giữ nguyên.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.940 | [-52.320, -41.446] |
| 1 | all | 77.545 | +0.000 | [+0.000, +0.000] |
| 1 | collision | 77.374 | -0.172 | [-0.409, +0.028] |
| 1 | restricted | 68.754 | -8.792 | [-18.523, -0.994] |
| 1 | permuted | 77.465 | -0.080 | [-0.235, +0.000] |
| 1 | mass | 77.528 | -0.017 | [-0.078, +0.021] |
| 2 | CLIP | 34.949 | -36.151 | [-45.072, -26.698] |
| 2 | all | 71.100 | +0.000 | [+0.000, +0.000] |
| 2 | collision | 71.136 | +0.037 | [-0.130, +0.245] |
| 2 | restricted | 68.921 | -2.179 | [-11.710, +5.441] |
| 2 | permuted | 71.125 | +0.026 | [+0.000, +0.073] |
| 2 | mass | 71.098 | -0.001 | [-0.004, +0.000] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
So với Route trên đúng 40 truy vấn mỗi lớp. Loại theo ngưỡng hiệu ứng hoặc CI.
