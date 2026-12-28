# P397 · Kiểm tra đường mang danh tính từ qua dấu chấm

Mẫu 40 sketch/lớp P350, 1.000 / 840 sketch, gallery đủ. Không đổi photo DD, 32.875 từ, một câu drawing, dot với β=90. Số sau dấu ± không được dùng để chọn cấu hình. CI 95% ghép theo lớp, 10.000 lượt, seed 42.

|Đường đến EOT|Ext-1 @all|Ext-2 @200|Thêm / mất top 32 Ext-1|Thêm / mất Ext-2|Từ ngoài 512 vào top 32|
|---|---:|---:|---:|---:|---:|
|DD|76,423|74,508|0 / 0|0 / 0|0 / 0|
|Chỉ trực tiếp|76,813|73,980|20 / 6|12 / 9|0 / 0|
|Chỉ qua dấu chấm|61,410|68,672|57 / 69|77 / 63|14 / 11|
|Tráo trạng thái dấu chấm|76,386|73,505|27 / 20|16 / 29|0 / 0|
|Trung bình trạng thái dấu chấm|76,996|74,546|18 / 6|17 / 10|0 / 0|

Giữ trực tiếp làm thay đổi +0,390 [−0,261, +1,017] / −0,528 [−1,778, +0,677]. Loại. Chặn cả hai đường làm vector EOT lệch tối đa 1,64e−7 mỗi tọa độ giữa các từ so với hàng đầu, thứ hạng số học không có nghĩa. Replay text lệch DD ≤9,54e−7. AP đối chứng trùng P350. Chỉ giữ đường gián tiếp có thể nâng tên hiếm gặp trong dự đoán DD do thiên lệch từ. Kiểm tra tách biệt ở P398. Chưa có đóng góp mới về phương pháp.

Chạy launch.py, fetch.py và report.py trên cache P308, P350, P351. Mã factor.py tách hàm tính bank và suy luận khỏi phần chấm. Chỉ dùng nhãn ở bước đánh giá.
