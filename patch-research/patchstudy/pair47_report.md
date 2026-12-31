# Chọn một patch sketch bằng 47 vị trí còn lại

Đã chạy CLIP ViT-B/32 đóng băng trên Tesla T4 qua training-free.ipynb. Giữ photo FP toàn ảnh. Ext-1 gồm 14.179 sketch và 17.100 photo. Ext-2 gồm 12.694 sketch và 12.552 photo. Mỗi sketch được mã hóa độc lập.

## Quy tắc và lý do thử

So sánh patch i với j bằng cùng một hướng FP. Đặt hai logit tại i, j thành âm vô cùng trong mỗi head và chuẩn hóa lại trên 47 vị trí. Chiếu thông điệp tổng hợp như FP thành vector đơn vị. Patch có cosine cao hơn với vector này được một điểm, hòa nhận nửa điểm. Chọn một patch nhiều điểm nhất sau 48 lần so. Chỉ dùng nhãn để đánh giá. Việc loại bỏ chỉ thực hiện ở đầu đọc cuối. Mười một block trước vẫn trao đổi thông tin. Giả thuyết là ảnh hưởng trực tiếp của hai ứng viên lên hướng FP gây sai khi so sánh.

| Phương án | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| FP | 69,159 | 64,692 |
| Patch gần FP nhất theo cosine | 66,964 | 63,286 |
| So theo 47 vị trí | 66,178 | 62,864 |
| Trần dùng nhãn chọn một trong 49 | 83,160 | 85,972 |

Chênh với cách chọn gần FP là −0,786 [−1,496, −0,054] và −0,422 [−1,308, +0,414]. Trên cặp có một patch vượt FP và một patch không vượt, độ chính xác trung bình theo sketch giảm từ 89,47% xuống 88,15% và từ 86,37% xuống 85,50%. Loại giả thuyết theo tiêu chí đã đặt. Khoảng 95% dùng bootstrap theo lớp, 10.000 lần, seed 42. Hai split đã được dùng trong nghiên cứu, chưa phải xác nhận độc lập.

## Hậu kiểm riêng những ứng viên gần FP

Xếp 49 patch theo cosine giảm dần với vector FP của chính sketch. Top k dưới đây không dùng attention, không gộp nhiều patch. Hai cột trần dùng nhãn để chọn đúng một patch từ k ứng viên, hoặc cho phép lấy cả FP. Kết quả chỉ mô tả mức tối đa trên dữ liệu đã chấm.

| k | Trần chỉ patch Ext-1 | Ext-2 | Trần có FP Ext-1 | Ext-2 |
|---|---:|---:|---:|---:|
| 1 | 66,96 | 63,29 | 72,06 | 69,41 |
| 2 | 71,68 | 69,68 | 74,14 | 72,46 |
| 3 | 74,38 | 73,39 | 75,74 | 74,85 |
| 5 | 77,60 | 77,84 | 78,14 | 78,33 |
| 49 | 83,16 | 85,97 | 83,27 | 86,00 |

Patch gần nhất thắng patch gần thứ hai ở 7.515/14.179 và 5.849/11.009 cặp khác AP. Khi cách nhau ít nhất 10 AP, tỷ lệ là 2.283/4.097 = 55,72% và 2.697/5.007 = 53,86%. Chênh tuyệt đối trung bình của nhóm sau là 31,11 và 31,85 AP. Trong 5 ứng viên, 85,68% và 79,54% sketch có patch thắng FP. Có 44,74% và 49,49% sketch đồng thời có patch thắng và patch mất ít nhất 10 AP so với FP.

## Giải thích và bước kiểm tra tiếp

Với f và p là vector đơn vị của FP và patch, tách p = a f + r, trong đó a là cosine với FP. Khi so hai photo x và y, chênh điểm bằng a nhân chênh điểm FP cộng tích vô hướng của r với x−y. Chọn theo a bỏ qua dấu của số hạng sau. Cần kiểm tra số lần hướng này đưa photo đúng vượt photo sai và ngược lại trên cùng sketch, so hai ứng viên gần FP nhất. Chỉ dùng nhãn để kiểm tra. Chưa có bằng chứng rằng có thể suy ra dấu đúng ở truy vấn mới.

[Mã](pair47.py) · [Kế hoạch](pair47_plan.md) · [Thống kê](pair47_stats.py) · [Mức trần](pair47_curve.py) · [Chênh theo cặp](pair47_gap.py)
