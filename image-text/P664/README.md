# P664–668 · Ảnh sai tăng điểm riêng theo lớp truy vấn

Giữ sketch DD. Chỉ đổi photo từ DD sang FP qua cùng 32.875 từ. Sau khi chấm đủ gallery, P664 dùng cùng 160 sketch và cùng 2.205 ảnh thuộc bốn lớp chung. Chênh FP so với DD ở AP toàn bảng đổi từ +2,34 sang −0,62 khi chuyển gallery Ext‑1 sang Ext‑2. Với 151 sketch mới của mẫu thứ hai, chênh đổi từ +2,18 sang +0,43. [Đối chứng](results664.csv)

[P665](results665.csv) và [P666](results666.csv) ghi nhận ảnh cưa đóng góp −5,49 và −5,15 điểm AP toàn bảng cho truy vấn cây khi đổi cách đọc trong Ext‑2. Hai cách phân rã cho cùng dấu. Chưa xác định nội dung nền từ các điểm này.

[P667](results667.csv) và [P668](results668.csv) dùng 20 sketch mỗi lớp để đo ảnh sai gây thiệt hại AP, 20 sketch còn lại để đo chênh log điểm, rồi đổi vai. P668 tách theo ảnh nguồn, 847 và 715 nguồn. So mức tăng với lớp bị nhầm trừ mức tăng với lớp khác, trừ cùng phép đo khi trọng số đều trong từng lớp photo. Mức chênh là 1,109 và 1,177, dương ở 25/25 và 21/21 lớp. Chiều ngược −0,043 và −0,034. Đây là đơn vị log tự nhiên, không phải mAP. Bootstrap theo lớp truy vấn 10.000 lượt seed 42. Gallery cố định, không suy diễn nhân quả. Cả hai split đều dùng phát triển. Không dùng nhãn, liên kết nguồn hoặc thống kê này ở bước truy hồi.

Tái lập bằng report664.py tới report668.py. P665sum lưu tổng phân rã và hash của tệp thứ hạng trên Kaggle. P666 chỉ đo Ext‑2. Kiểm tra điều kiện trong các tệp kế hoạch đi kèm.
