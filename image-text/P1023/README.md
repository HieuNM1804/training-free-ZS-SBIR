# P1023 · Biến thiên giữa các bản vẽ cùng ảnh nguồn

Hậu kiểm trên AP từng sketch đã lưu từ P1014, P376 và liên kết P609. 14.179 và 12.694 truy vấn. Kiểm thứ tự đường dẫn và nhãn. Không dùng quan hệ nguồn khi truy hồi. R là trung bình bình phương chênh lệch giữa hai bản vẽ khác nhau cùng nguồn chia cho cùng đại lượng khi khác nguồn cùng lớp. Mỗi truy vấn có trọng số như nhau, lấy hết các đối tác hợp lệ. Bỏ đúng một truy vấn Ext-1 không có bạn cùng nguồn khi tính R. Chỉ số còn lại giữ đủ dữ liệu. Tỉ lệ phương sai trong nguồn là tổng bình phương quanh trung bình nguồn chia tổng bình phương quanh trung bình chung.

| Đại lượng | R Ext-1 [CI 95%] | R Ext-2 [CI 95%] | % phương sai trong nguồn |
|---|---:|---:|---:|
| AP P376 | 0,728 [0,675, 0,783] | 0,822 [0,771, 0,866] | 51,80 / 55,16 |
| 1 trừ cận AP khi chỉ sửa trong tỷ số 2 | 0,762 [0,709, 0,813] | 0,869 [0,838, 0,899] | 56,53 / 66,44 |
| Δ AP N49 trừ DD | 0,961 [0,943, 0,982] | 0,960 [0,930, 0,990] | 70,73 / 73,96 |

Mức tăng do đổi query N49 thay đổi mạnh dù giữ ảnh nguồn. R không phải tỉ lệ lỗi hay hiệu ứng nhân quả. Phép đo khác P609, P978 ở chỗ so độ lớn tổn thất thay vì danh tính đối thủ. Dùng [đăng ký](plan.md), [bảng](effects1023.csv), report1023.py. Bootstrap ghép lớp 10.000 lượt seed 42. Không chấm thêm trên GPU. Tập phát triển đã được quan sát nhiều lần.
