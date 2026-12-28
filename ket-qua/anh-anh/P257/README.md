# P257 · Bằng chứng chỉ thuộc về một từ

Ghi trước 04h37 ngày 27/12/2026. P254 Ext-2 mất 17,45 điểm trung bình ở 7 lớp thiếu tên nguyên văn khi cắt từ, trong khi 14 lớp kia tăng 5,52 điểm. P255 không phân biệt được hai nhóm bằng khối lượng xác suất toàn sketch. Cạnh tranh giữa từ gần nghĩa có thể đã che phần bằng chứng dành riêng cho chi tiết hình ảnh. Đối thuyết là chỉ cần bớt số từ có quyền bỏ phiếu.

Chỉ dùng 20.931 tên của Open Images và thuộc tính boxable gốc. Với mỗi tên không boxable u, lấy b có văn bản gần nhất trong tập boxable sau trừ tâm và chuẩn hóa. Tên gần không mặc nhiên là cấp cha. Trên sketch thay q_u bằng max(q_u−q_b,0), giữ các q_b. Đây là độ dài khoảng ngưỡng t sao cho q_b < t ≤ q_u. Photo giữ nguyên phân phối trên tất cả từ. Tích vô hướng gốc, một lượt RGB, beta cũ 90, không tham số mới. Bộ chấm chẩn đoán riêng mới dùng nhãn để phân nhóm.

Pilot seed 42, 40 sketch/lớp, toàn gallery trên từng split. Dự đoán sửa nhiều cặp hơn phá ở hợp top 200, tăng AP nhóm có tên và tránh mất AP ở nhóm thiếu tên so với cắt cứng. Bác bỏ nếu tăng dưới 1,5 điểm, cận dưới CI ghép theo lớp không dương, không hơn tráo liên kết giữ histogram hoặc không hơn chỉ giữ q_u khi q_u > q_b. So với P254, P255 và Route trên cùng tập. Bản chất gần triệt cạnh tranh bên, chưa xác lập novelty. Không dùng để thay điều kiện trên 80 cho cả hai bộ.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.940 | [-52.320, -41.446] |
| 1 | all | 77.545 | +0.000 | [+0.000, +0.000] |
| 1 | exclusive | 75.891 | -1.654 | [-2.982, -0.549] |
| 1 | restricted | 68.754 | -8.792 | [-18.523, -0.994] |
| 1 | permuted | 77.502 | -0.043 | [-0.166, +0.043] |
| 1 | hard | 76.083 | -1.462 | [-2.636, -0.494] |
| 2 | CLIP | 34.949 | -36.151 | [-45.072, -26.698] |
| 2 | all | 71.100 | +0.000 | [+0.000, +0.000] |
| 2 | exclusive | 70.097 | -1.002 | [-3.057, +0.429] |
| 2 | restricted | 68.921 | -2.179 | [-11.710, +5.441] |
| 2 | permuted | 71.103 | +0.003 | [-0.060, +0.063] |
| 2 | hard | 70.250 | -0.849 | [-1.989, -0.027] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
So với Route trên đúng 40 truy vấn mỗi lớp. Loại theo ngưỡng hiệu ứng hoặc CI.
