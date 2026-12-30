# P1014 · Tái lập độc lập từ RGB, giới hạn của sửa cặp sát điểm

Ở P1012 việc kiểm SHA trước khi khóa tiến trình đi qua tệp có cả hai miền, mặc dù điểm chỉ dùng các hàng photo. Ở đây không mở cache ảnh. Nạp checkpoint cùng từ điển rồi khóa quyền đọc tệp trước khi nhận photo và từng sketch RGB qua pipe riêng. P376, beta 90. Chấm bằng KD trên từng truy vấn. Xác minh SHA của RGB gallery, thứ tự đường dẫn cả hai phía và toàn bộ 14 cột mỗi truy vấn khớp P1012. Hai tập đã dùng để phát triển.

Giữ nguyên thứ tự mọi cặp có chênh lệch log điểm gốc trên 0,05 và không hòa theo KD. Các cặp khác được phép sắp tối ưu bằng nhãn sau chấm theo [P1011](../P1011/README.md). Đây là giới hạn khi can thiệp bị ràng buộc, không phải mAP của phương pháp mới.

| Tập | n | P376 | Cận dùng nhãn | Tăng tối đa và CI 95% |
|---|---:|---:|---:|---:|
| Ext-1 @all | 14.179 | 76,44222 | 77,07273 | 0,63051 [0,53441, 0,73274] |
| Ext-2 @200 | 12.694 | 75,32191 | 76,37859 | 1,05668 [0,79649, 1,36701] |

Ext-2 có 671 sketch không có ảnh đúng trong top 200. Tối đa 46 có thể lấy được hit đầu tiên. Nếu không cho giảm số hit, cận còn 76,22157. Mở giới hạn thành tỷ số hai lần cho cận 84,90203 / 88,08542. Cận này không cho biết có thể tìm ra tín hiệu hợp lệ để đạt được hay không. Chuyển sang kiểm chứng trên các lỗi rộng hơn, giữ cặp sát điểm làm đối chứng.

[Đăng ký](plan.md) · [Theo lớp](classes1014.csv) · [Bảng](effects1014.csv). Bootstrap ghép lớp 10.000 seed 42. Dùng môi trường P930, chạy p1014.py qua transfer và fetch rồi report1014.py. Hai T4 mất 563,89 và 436,96 giây. Sai khác AP so KD tối đa 2,04e-7 và 1,76e-7. So P376 lưu cũ, khác tối đa 0,0062 và 0,1117 điểm từng sketch. Kết quả là giới hạn có nhãn cho phép can thiệp xác định trước. Chưa có phương pháp đạt mục tiêu.
