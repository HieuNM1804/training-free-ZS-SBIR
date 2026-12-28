# P267 · Phi tuyến khi gộp theo vị trí

Đăng ký ngày 27/12 trước chạy. P261/fallback cho thấy 258/268 và 288/305 ca có tên ngoài 32 từ đầu không khớp lại trong 10 từ đầu ở tầng trước. P244–245 bỏ từng vị trí, P250 thay logit bằng kỳ vọng theo từng head. Ở đây giữ chính xác thông điệp trung bình cho từng head rồi kiểm tra tác động của việc nhiều head cùng đọc một vị trí qua MLP cuối. Gọi m là trung bình Route từng head. Đưa m+V_i−mean(V) vào khối cuối, lấy trung bình biểu diễn sau MLP rồi chuẩn hóa trước tra từ. Đối chứng tráo i theo từng head, bỏ MLP trên phần biến thiên, đổi thứ tự LayerNorm và trung bình, phát lại. Dự đoán sửa nhiều hơn phá ở nhóm trượt, tăng ảnh đúng vào top 200, thắng tráo và CI lớp dương. Loại dưới +2 và +1,5 lần lượt. Chỉ evaluator so khớp top 5 tại từng vị trí với nhãn, so độ phủ khi tráo. Cùng gallery, seed 42, beta 90, một ảnh RGB, không ghép điểm. Không nhận mới cho kỳ vọng sau hàm phi tuyến.

## Kết quả trên mẫu phát triển

40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.

| Split | Đọc | mAP | Δ | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.028 | [-51.417, -40.719] |
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | aligned | 76.149 | -0.485 | [-1.115, +0.038] |
| 1 | shift | 75.998 | -0.635 | [-1.274, -0.074] |
| 1 | frozen | 75.154 | -1.480 | [-2.244, -0.783] |
| 1 | preLN | 77.007 | +0.374 | [+0.008, +0.747] |
| 1 | replay | 76.633 | +0.000 | [-0.000, +0.000] |
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | aligned | 73.509 | +0.568 | [-0.513, +1.700] |
| 2 | shift | 73.074 | +0.133 | [-0.928, +1.318] |
| 2 | frozen | 72.732 | -0.209 | [-1.760, +1.647] |
| 2 | preLN | 73.162 | +0.221 | [-0.771, +1.002] |
| 2 | replay | 72.941 | +0.000 | [-0.000, +0.000] |

Bảng chi tiết gồm [class_ap.csv](class_ap.csv), [localization.csv](localization.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv).
