# P256 · Đảo vai chủ thể và bối cảnh

Từ P254 và P255. Giới hạn 601 tên theo sketch không thể đạt 80 trên Ext-2. Kiểm định vai trò từng khái niệm trong 20.931 tên. CLIP chấm hai câu có cùng từ, khác vị trí của tên so với an object. Với mỗi từ w, nhân xác suất tên ở sketch với xác suất vai chủ thể có điều kiện theo hai câu, sigmoid của 90 lần hiệu cosine. Giữ photo nguyên. Đối chứng đảo nghĩa, hoán vị từ và chỉ đọc câu dài. Không có nhãn hay tập boxable trong suy luận. Bác bỏ nếu dưới +1,5 hoặc không vượt tráo trên mỗi split. Pilot 40 mỗi lớp. Chưa xác nhận tính mới.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.940 | [-52.320, -41.446] |
| 1 | all | 77.545 | +0.000 | [+0.000, +0.000] |
| 1 | subject | 76.935 | -0.610 | [-1.190, -0.088] |
| 1 | context | 77.741 | +0.196 | [-0.425, +0.775] |
| 1 | permuted | 76.519 | -1.026 | [-2.454, +0.234] |
| 1 | long | 77.857 | +0.312 | [-0.574, +1.349] |
| 2 | CLIP | 34.949 | -36.151 | [-45.072, -26.698] |
| 2 | all | 71.100 | +0.000 | [+0.000, +0.000] |
| 2 | subject | 70.195 | -0.904 | [-1.479, -0.332] |
| 2 | context | 71.976 | +0.877 | [-0.005, +1.720] |
| 2 | permuted | 68.996 | -2.104 | [-3.872, -0.585] |
| 2 | long | 71.735 | +0.636 | [-0.519, +1.879] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
So với Route trên đúng 40 truy vấn mỗi lớp. Loại theo ngưỡng hiệu ứng hoặc CI.
