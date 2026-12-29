# P846–848 · Các từ ngoài top 32 còn gì trong patch?

[Thiết kế](plan.md) · [Đối chứng bản khác](results.csv) · [Lợi ích từ đơn](test847.csv) · [Cố định từ](test848.csv)

Hậu kiểm trên mẫu P767, 1.000 / 840 sketch. Từng lượt mã hóa chỉ nhận một sketch RGB. Toàn bộ hạng 1–32 trùng P813. Lưu chỉ số từ và thống kê float16. Khoảng 95% bootstrap lớp, seed 42, 10.000 lượt. Đây là độ chính xác lựa chọn theo cặp, chưa phải mAP.

P846 ghép từng cặp sát hạng 33–256 khi đúng một từ có ở top 32 bản kia. Trên 8.385 / 7.404 cặp, đồng thuận vị trí chỉ thắng 42,74% / 43,78%, thua dịch vòng −6,24 / −3,70 điểm. Loại. Tổng đóng góp có dấu đạt 61,58% / 60,76% nhưng khác nguồn cùng lớp cũng đạt 62,37% / 62,35%. Không quy về nhận ra ảnh nguồn.

P847 xét tất cả cặp trừ cặp chứa tên lớp. Dùng chênh AP một từ P302 làm trọng số. Tổng có dấu chọn bên có AP cao hơn đạt 63,77% / 60,14%, hơn hạng +13,45 / +9,73 điểm. P848 ghép cùng hai từ trong khoảng nửa đến gấp đôi hạng trên sketch lớp khác. Phần hơn đối chứng còn 2,56 [1,12, 4,19] / 2,17 [1,13, 3,36] điểm, chỉ phủ 29,39% / 36,30% trọng số. Đối chứng được giữ cố định trong bootstrap.

Dùng build.py lấy mã từ P630/P829 rồi transfer.py abd630 p846 launch, fetch.py p846. Tái lập từ hai npz bằng report.py, report847.py và report848.py.
