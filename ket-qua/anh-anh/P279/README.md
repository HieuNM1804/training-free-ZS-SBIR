# P279. Khi một từ xếp thấp có thể sửa thứ hạng

Chẩn đoán có nhãn sau chấm trên 40 truy vấn mỗi lớp, giữ nguyên mọi photo. Chọn từ cho AP cao nhất trong 32 từ của sketch dùng toàn bộ gallery. Đây là con số lạc quan do chọn sau khi biết đáp án. Kiểm tra chuyển nửa gallery riêng ở P274 và P277.

## Ext-1

Trong 166/1000 truy vấn có thể tăng trên 20 AP, từ chọn sau chấm trùng chính xác tên lớp ở 30 trường hợp. Hạng trung vị là 16. Precision tăng ở 143/166 và trung bình từ 44.79 lên 87.83. Vẫn còn 0 trường hợp precision không quá 5%.

## Ext-2

Trong 259/840 truy vấn có thể tăng trên 20 AP, từ chọn sau chấm trùng chính xác tên lớp ở 19 trường hợp. Hạng trung vị là 17. Precision tăng ở 250/259 và trung bình từ 27.04 lên 71.42. Vẫn còn 12 trường hợp precision không quá 5%.

So sánh chuỗi chính xác không bao hàm đồng nghĩa. Không lấy từ trong bảng làm tài nguyên suy luận. Xem [từng lớp](winner.csv), [độ sâu](depth_ceiling.csv) và [precision](precision_checks.csv).