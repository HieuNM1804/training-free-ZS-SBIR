# P258 · Kiểm tra tín hiệu từ patch theo độ sâu

P236 cho thấy nhóm AP dưới 20 hiếm khi gọi đúng tên. Có thể bằng chứng đã xuất hiện ở các patch trước block 11 rồi bị cập nhật cuối làm suy yếu. Kiểm định bằng thay 49 trạng thái đầu vào attention cuối của sketch bằng trạng thái đã có sau các block 10, 9, 8, 7, 6. Giữ CLS sau 11, query cố định, MLP, LayerNorm, photo, text 32.875 và β 90. Dùng 40 sketch mỗi lớp seed 42. Các đối chứng chấm riêng trong cùng một lượt ảnh. Chỉ lưu ID 10 từ đầu trong evaluator cho phân tích sau xếp hạng.

Đo AP chính, sửa và phá cặp, nhóm khó có AP Route dưới 20, tỷ lệ tên đúng trước và sau. Ưu tiên kề 10 so 11. Ngưỡng +1,5 và CI lớp ghép dương cả hai. Cực đại hậu nghiệm qua các độ sâu chỉ để ước tính dư địa. Không suy từ thất bại của đầu đọc block 12 rằng các tầng trước không có thông tin. Đây là chẩn đoán, chưa phải đóng góp.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.028 | [-51.417, -40.719] |
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | d10 | 74.153 | -2.480 | [-4.654, -0.529] |
| 1 | d9 | 61.805 | -14.829 | [-20.979, -9.086] |
| 1 | d8 | 55.804 | -20.829 | [-26.697, -15.395] |
| 1 | d7 | 48.734 | -27.899 | [-33.944, -21.989] |
| 1 | d6 | 35.501 | -41.133 | [-48.277, -34.012] |
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | d10 | 72.530 | -0.411 | [-3.793, +3.100] |
| 2 | d9 | 62.664 | -10.277 | [-18.142, -2.655] |
| 2 | d8 | 53.588 | -19.354 | [-28.102, -10.951] |
| 2 | d7 | 51.473 | -21.468 | [-30.741, -12.349] |
| 2 | d6 | 42.954 | -29.988 | [-40.179, -19.606] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
So với Route trên đúng 40 truy vấn mỗi lớp. Loại theo ngưỡng hiệu ứng hoặc CI.
