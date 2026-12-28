# P266 · Tách độ gần với câu thiếu chủ thể

P261 và P264 cho thấy 32 từ có thể giải thích nhiều lớp. P249 có tương tác giữa mạo từ và miền. P251 không vượt ngưỡng khi loại thay đổi giữa các câu. Kiểm tra phần thay đổi giữa các từ trong một câu. Vô hiệu hóa cột attention của token 5 trên mọi đường đến dấu chấm và EOT ở cả 12 tầng. Vector b ở EOT phải bất biến với danh tính từ. Với t và b đơn vị, logit có hạng (q·b)(t·b) ngay cả khi hướng nội dung vuông góc với q. P266 bỏ đúng hạng này bên sketch. Đối chứng chuẩn hóa lại hướng, trừ trục tâm từ, tráo tọa độ của hạng bị trừ, chỉ đọc hạng này. Photo giữ nguyên. Bác nếu dưới +2 ở Ext-1, +1,5 ở Ext-2 hoặc CI lớp không dương, không hơn tráo và tâm. Dùng Route, 32.875 từ, beta 90, seed 42. Trừ trục có nhiều tiền lệ. Chỉ diễn giải nguyên nhân khi kiểm tra cạnh tranh thứ hạng ủng hộ.

## Kết quả trên mẫu phát triển

40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.

| Split | Đọc | mAP | Δ | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.028 | [-51.417, -40.719] |
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | axis | 76.453 | -0.180 | [-2.664, +3.147] |
| 1 | angle | 73.284 | -3.349 | [-4.598, -1.889] |
| 1 | mean | 76.406 | -0.227 | [-2.755, +3.143] |
| 1 | shuffle | 69.781 | -6.852 | [-10.287, -3.733] |
| 1 | alone | 4.575 | -72.058 | [-76.731, -66.926] |
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | axis | 69.648 | -3.293 | [-9.695, +1.561] |
| 2 | angle | 68.722 | -4.219 | [-6.728, -1.014] |
| 2 | mean | 69.521 | -3.420 | [-9.790, +1.329] |
| 2 | shuffle | 67.025 | -5.917 | [-11.223, -0.540] |
| 2 | alone | 6.632 | -66.309 | [-73.910, -57.904] |

Bảng chi tiết gồm [class_ap.csv](class_ap.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv).
