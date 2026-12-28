# P259 · Phân rã key và value

P258 Ext-2 khi dùng trạng thái 10 thay 11 ở sketch, sửa 4,39 và phá 4,80 điểm. Thay đồng thời cũng làm mất 37 lần khớp tên ròng. Có thể block 11 viết thêm nội dung phân loại hữu ích vào value nhưng đồng thời làm lệch vị trí đọc ở key. Thử K10 V11 so với K11 V11, hoán đổi ngược K11 V10 và thay cả hai. Đo riêng sau attention 11 trước MLP ở mỗi đường. Giữ nguyên residual CLS, MLP12, photo và 32.875 token. Cùng một lượt, không thêm tham số. Nếu Δ dưới 1,5 hoặc CI theo lớp không dương thì bác bỏ ứng viên. Nhóm khó chọn bằng AP chỉ dùng chẩn đoán. So với P198 và TraceCLIP, đây là đối chứng nhân quả cho độ sâu, chưa có tuyên bố mới.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.028 | [-51.417, -40.719] |
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | K10 | 76.113 | -0.520 | [-1.095, -0.042] |
| 1 | V10 | 74.927 | -1.707 | [-3.531, -0.059] |
| 1 | KV10 | 74.153 | -2.480 | [-4.654, -0.529] |
| 1 | Km | 76.075 | -0.558 | [-1.127, -0.061] |
| 1 | Vm | 73.906 | -2.727 | [-4.375, -1.167] |
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | K10 | 72.359 | -0.582 | [-1.625, +0.407] |
| 2 | V10 | 73.481 | +0.540 | [-2.620, +3.904] |
| 2 | KV10 | 72.530 | -0.411 | [-3.793, +3.100] |
| 2 | Km | 72.409 | -0.532 | [-1.433, +0.290] |
| 2 | Vm | 72.761 | -0.180 | [-3.975, +3.796] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
So với Route trên đúng 40 truy vấn mỗi lớp. Loại theo ngưỡng hiệu ứng hoặc CI.
