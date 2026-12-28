# P226 · Bỏ β ở sketch có giúp cùng truy vấn qua các cách đọc?

Điểm trung bình đều tăng khi bỏ β cuối phía sketch và giữ β phía photo. Trên cùng truy vấn, kết quả qua 49 patch bền với bốn mẫu tiền tố, nhưng chưa có bằng chứng nhóm này trùng với nhóm được lợi trên CLIP gốc nhiều hơn mức kỳ vọng trong lớp. Cần phân biệt hiệu ứng của dịch chung lên cosine gốc với tác động lên phân bố token. Phép thử tiếp theo [P223](../P223/plan.md) tách riêng thành phần dịch của value, ở vị trí khác trong CLIP.

## Thay tiền tố trên cùng sketch

Ghép 14.179 sketch của [P207](../P207/README.md) và [P210](../P210/README.md) theo ID, cùng 17.100 photo kể cả bản trùng. Kiểm tra SHA-256 của 284 đoạn, cùng gallery và hai chỉ số từng sketch khớp ở chín cấu hình chung. Phân tích hậu nghiệm tập phát triển Ext-1. CI95 bootstrap 25 lớp ghép cặp, 10.000 lượt, seed 42. Bảng lấy mức thay đổi AP nhỏ nhất trên các điều kiện cho từng sketch rồi lấy trung bình, tính bằng điểm phần trăm. Đây là phép đo độ bền. Không chọn cấu hình theo truy vấn.

| Thay đổi | Tăng hết | Giảm hết | Khác dấu | Trung bình mức thấp nhất [CI95] | Lớp tăng |
|---|---:|---:|---:|---:|---:|
| Bỏ β sketch, giữ β photo | 9.655 | 1.744 | 2.780 | +5,240 [2,588 đến 8,378] | 21 |
| Bỏ β sketch, đã tắt β photo | 9.104 | 1.941 | 3.134 | +2,022 [−0,389 đến 4,665] | 14 |
| Bật β photo, đã tắt β sketch | 6.176 | 4.386 | 3.617 | −0,932 [−1,750 đến −0,114] | 7 |
| Bỏ β sketch, cả tám điều kiện | 7.898 | 876 | 5.405 | +0,917 [−1,217 đến 3,316] | 13 |

H1 đạt với AP toàn bảng. Riêng AP@200, mức thấp nhất trung bình chỉ +0,987 [−1,029 đến 3,334] với 6.658 trường hợp có biên dưới hoặc trên bằng 0. Dấu âm ở hàng thứ ba của bảng không cho phép kết luận mức tăng trung bình từng mẫu là âm.

## Trùng truy vấn so với kỳ vọng trong lớp

B là biến cố tăng AP ở cả bốn mẫu khi giữ β photo và bỏ β sketch. A là tăng AP với cùng can thiệp trên đường đọc ở từng hàng. Kỳ vọng ghép độc lập bằng tổng n_c P(A|c) P(B|c) chia cho 14.179. Dùng số sketch n_c của từng lớp c. Không giả định tỷ lệ tăng như nhau giữa các lớp.

| Đường đọc A | Cùng tăng | Thực tế | Kỳ vọng | Vượt kỳ vọng, điểm % [CI95] | Lớp vượt |
|---|---:|---:|---:|---:|---:|
| CLIP gốc | 7.318 | 51,61% | 51,64% | −0,031 [−0,727 đến 0,663] | 9 |
| CLS qua text | 6.758 | 47,66% | 47,07% | +0,593 [−0,726 đến 2,071] | 15 |
| FP sketch, Route photo qua text | 8.556 | 60,34% | 54,15% | +6,196 [3,951 đến 8,542] | 23 |

H2 trượt. Phần giao vượt kỳ vọng rõ nhất khi giữ cùng đường đọc FP của sketch và thay đường đọc photo. Cùng dùng text với CLS chưa cho kết quả tương tự. So sánh này còn khác đường đọc photo, không chứng minh quan hệ nhân quả. Chỉ xét dấu AP nên chưa biết có cùng bộ ba được sửa. Không suy ra độc lập thống kê từ khoảng chứa 0.

Xem [kế hoạch](plan.md) và [kết quả](decision.json). Chạy `python check.py` từ thư mục chứa `ket-qua` với hồ sơ P207, P210 nguyên bản. Phân tích sau đánh giá, không cần huấn luyện hay suy luận lại.
