# P265 · Sức hút chung của key bên trong sketch

P264 cho thấy ở nhóm khó, các từ có thể cùng dẫn tới một lớp sai. P258 và P259 cho thấy thay toàn bộ value hoặc key bằng tầng trước cũng phá bằng chứng đúng. Giả thuyết là block 11 ghi lại một phần phụ thuộc vào đích nhận attention nhưng không phụ thuộc nơi phát. Trên logit patch→patch trừ trung bình cột, giữ nguyên tổng xác suất dành cho 49 patch của từng hàng. Phần chênh log odds giữa hai hàng đối với hai đích giữ nguyên. Không có tham số mới. Đối chứng tráo cột, chỉ giữ sức hút chung, chỉ sửa hàng CLS và phát lại chính xác. Một lượt ảnh cho mỗi phép, giữ cùng residual, MLP, Route 12, β90, 32.875 từ, photo nguyên. Bác nếu không tăng ít nhất 1,5 trên mỗi split, CI ghép lớp không dương hoặc không vượt tráo. Đo tỷ lệ phương sai logit do trung bình cột, độ tập trung theo head, đảo cặp và lỗi mới. Các nhóm AP thấp chỉ mô tả. Đây là kiểm tra nhân quả cục bộ. Phép trừ tâm tự nó chưa chứng minh tính mới.

## Kết quả trên mẫu phát triển

40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.

| Split | Đọc | mAP | Δ | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.028 | [-51.417, -40.719] |
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | center | 76.539 | -0.094 | [-0.473, +0.228] |
| 1 | permute | 76.656 | +0.023 | [-0.148, +0.209] |
| 1 | only | 76.515 | -0.118 | [-0.589, +0.314] |
| 1 | cls | 76.540 | -0.093 | [-0.277, +0.099] |
| 1 | replay | 76.633 | +0.000 | [-0.000, +0.000] |
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | center | 72.829 | -0.113 | [-0.582, +0.410] |
| 2 | permute | 72.893 | -0.048 | [-0.395, +0.318] |
| 2 | only | 72.475 | -0.467 | [-1.320, +0.476] |
| 2 | cls | 72.924 | -0.017 | [-0.475, +0.411] |
| 2 | replay | 72.941 | -0.000 | [-0.000, +0.000] |

Bảng chi tiết gồm [class_ap.csv](class_ap.csv), [contrasts.csv](contrasts.csv), [heads.csv](heads.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv).
