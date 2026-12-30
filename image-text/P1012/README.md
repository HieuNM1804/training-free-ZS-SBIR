# P1012 · Cận của việc chỉ sửa các cặp sát điểm

P376 với N49 ở sketch, F49 ở photo, 32.875 từ, beta 90. Từng sketch RGB, gallery đầy đủ, hai tập phát triển. Giữ nguyên thứ tự mọi cặp có chênh lệch log điểm gốc trên 0,05 và không hòa theo KD. Các cặp khác được phép sắp tối ưu bằng nhãn sau chấm theo [P1011](../P1011/README.md). Đây là giới hạn khi can thiệp bị ràng buộc, không phải mAP của phương pháp mới.

| Tập | n | P376 | Cận dùng nhãn | Tăng tối đa và CI 95% |
|---|---:|---:|---:|---:|
| Ext-1 @all | 14.179 | 76,44222 | 77,07273 | 0,63051 [0,53441, 0,73274] |
| Ext-2 @200 | 12.694 | 75,32191 | 76,37859 | 1,05668 [0,79649, 1,36701] |

Ext-2 có 671 sketch không có ảnh đúng trong top 200. Tối đa 46 có thể lấy được hit đầu tiên. Nếu không cho giảm số hit, cận còn 76,22157. Mở giới hạn thành tỷ số hai lần cho cận 84,90203 / 88,08542. Cận này không cho biết có thể tìm ra tín hiệu hợp lệ để đạt được hay không. Chuyển sang kiểm chứng trên các lỗi rộng hơn, giữ cặp sát điểm làm đối chứng.

[Đăng ký](plan.md) · [Bảng](effects1012.csv) · [Theo lớp](classes1012.csv). Bootstrap ghép lớp 10.000 seed 42. Chạy p1012.py trên Kaggle sau P871 và P931b rồi report1012.py. 711,8 / 576,9 giây, dùng lại chỉ mục photo đã kiểm SHA. Đối chiếu P1011 khớp mọi hàng chung. KD kiểm định kỳ sai số dưới 1,4e-7 AP. So với P376 lưu cũ, sai lệch lớn nhất từng truy vấn 0,0062 / 0,1117 điểm, chưa khẳng định đồng nhất tuyệt đối thứ hạng. Không dùng kết quả này để khóa phương pháp.

**Cập nhật kiểm toán.** Lần này SHA đọc cả cache hỗn hợp lúc khởi tạo. Dùng [bản chạy lại từ RGB](../P1014/README.md) để kiểm chứng.
