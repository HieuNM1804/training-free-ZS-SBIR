# P784–785 · Thiệt hại sau khi đã có ảnh đúng

[P784](plan.md) · [Toàn tập](results.csv) · [P785](p785.md) · [Các đảo](results785.csv).

P376 có 1.926 / 2.331 truy vấn có ảnh đúng trong 200 đầu nhưng AP chuẩn dưới 50. Nhóm này làm mất tương ứng 9,905 / 14,989 điểm mAP toàn tập. Kể cả oracle chọn theo AP giữa bốn cách đọc P376 chỉ trong nhóm này cũng chỉ thêm được 1,239 / 3,172 điểm. Chẩn đoán dùng nhãn sau chấm.

P785 dùng lại 1.000 / 840 sketch P767, có 124 / 147 sketch thuộc nhóm trên. AP từng truy vấn giống P767. Xét các đảo nghiêm ngặt trong top 200 theo khối thiệt hại AP@200. Chỉ 3,23% / 8,62% cùng từ trội. Bỏ riêng từ đóng góp lớn nhất của ảnh sai cho từng cặp đảo ngược 82,75% / 72,78%, bỏ từ có xác suất sketch cao nhất đảo 10,34% / 13,76%. Không dùng P785 để suy ra gain trên AP. P445 cho thấy một thay đổi chung cho toàn truy vấn có thể không sửa được ảnh đầu. P559 cho thấy ảnh đúng cũng dễ phụ thuộc vào một từ. Cần đối chứng đảo đúng trước khi chọn cơ chế. Tái lập bằng report.py và report785.py.
## P786 · Đối chứng chiều ngược lại

[Khóa trước](p786.md) · [Kết quả](results786.csv). Sau ghép cùng sketch theo hạng ảnh thua, biên log điểm và tỷ trọng từ trội của ảnh thắng, xóa từ trội của ảnh thắng có tỷ lệ sửa trừ phá −0,19 [−1,20, +0,64] / +0,63 [−1,13, +2,84] điểm phần trăm trong nhóm có hit nhưng AP dưới 50. Chỉ ghép được 7,37% / 8,44% khối đảo. Tỷ lệ sửa thô 82,75% / 72,78% ở P785 không đủ chứng minh có thể phát hiện khi nào cần xóa. Không đạt ngưỡng 10 điểm. Loại can thiệp phạt từ trội. Tất cả phép xóa chỉ là hậu kiểm trên từng cặp. Không áp dụng cho điểm benchmark. Chạy report786.py.
## P787 · Hai ảnh cùng dựa vào một từ

[Thiết kế](p787.md) · [Bảng](results787.csv). Trên 6.976 / 25.256 cặp cùng từ trội có chênh log điểm dưới 0,1 trong 200 ảnh đầu, bỏ hướng từ trội chung trước cosine chỉ làm AUC đổi +0,014 [−0,338, +0,460] / −0,222 [−0,424, +0,136] điểm phần trăm so với cosine trực tiếp. Không đạt điều kiện. So với tráo trục cũng không rõ. Oracle giữ nguyên tập 200 ảnh và các vị trí của mỗi từ trội, chỉ đặt ảnh đúng của từ đó lên các vị trí đầu trong nhóm, tăng AP@200 trên mẫu 0,929 [0,589, 1,337] / 3,355 [2,031, 4,832]. Không phải trần AP toàn bảng hay số mAP của mô hình.

Bản đầu P787 tính cả hòa khi ảnh sai được xếp trước, lệch khối so P785 trên 4 / 7 truy vấn. P787b tách hòa theo đúng điểm KD. Chạy report787.py kiểm tra khối chênh đúng bằng hòa, AP gốc và từng truy vấn. Không dùng thông tin nhóm khi xếp hạng.
## P788 · Đổi hạng qua từng số hạng

[Thiết kế](p788.md) · [Kết quả](results788.csv). Trong nhóm đã có ảnh đúng nhưng AP thấp và hai từ trội khác nhau, phần lỗi có lợi thế từ sketch là 49,99% và 60,21%, phía photo 58,21% và 48,14%. Không đạt ngưỡng hai phần ba. Triệt phần do các từ còn lại đảo lại 32,29% và 34,40% của khối sai, đồng thời phá 15,39% và 22,78% của khối đúng theo trọng số P786. Chênh 16,90 [5,31, 26,99] và 11,62 [4,15, 19,39] điểm phần trăm. Tại nhóm còn lại không tách được. Đây là thống kê chọn theo điểm P376, hai mẫu số khác nhau. Không thể gọi là gain. Tái lập bằng report788.py.
## P789 · Cực đại thay tổng trên toàn gallery

[Thiết kế](p789.md) và [kết quả](results789.csv). DD và P376 tái lập từng AP của P767. Dùng cực đại trên mọi từ thay cho tổng đạt 74,443 và 76,606, so với 76,177 và 76,852. So P376 là −1,734 [−2,756, −0,770] và −0,246 [−1,670, +1,171]. Bỏ từ mạnh nhất còn 70,752 và 73,062. Loại cả hai. Nhóm P376 trúng 200 nhưng AP thấp tăng 6,258 ở Ext‑2, đóng góp +1,095 toàn mẫu. Nhóm khác mất 1,341. Nhóm AP thấp được chọn theo chính P376 nên không suy ra một cổng chọn hữu ích. Chạy report789.py.
## P790 · Mức tăng khi thay cách xác định nhóm khó

[Thiết kế](p790.md) · [Kết quả](results790.csv). Giữ cùng hiệu AP của phép cực đại trừ P376, chỉ thay tiêu chí chọn nhóm đã trúng nhưng AP dưới 50. Trên Ext‑2, chọn nhóm theo P376 đạt +6,26, theo chính phép cực đại là −1,38, trung bình đối xứng hai chỉ báo +2,31 [−0,78, +5,29], theo bản vẽ kia cùng nguồn +0,77 [−1,45, +2,52]. Trên Ext‑1 chọn theo bản còn lại là −1,82 [−3,29, −0,06]. Dù biết đáp án để chọn thứ tự tốt hơn cho từng sketch, mAP mẫu chỉ đạt 76,864 và 78,908. Bác chuyển giữa hai phép theo nhóm. Không đưa bản vẽ cùng nguồn hay nhãn vào đường suy luận. Trần chỉ áp dụng cho phép chọn một trong hai thứ tự này và mẫu 1.000 / 840, không giới hạn phương pháp khác. Chạy report790.py để tái lập.
## P791 · Kiểm tra mẫu số AP@200

[Thiết kế](p791.md) · [Kết quả](results791.csv). Trong 147 truy vấn Ext‑2 của P789 có ảnh đúng nhưng AP P376 dưới 50, thay tổng bằng cực đại làm AP tăng 6,258 và P@200 tăng 5,820 [1,847, 11,157] điểm phần trăm. Trong 95 lượt tăng AP, 10 có số ảnh đúng giảm. Gọi H là số ảnh đúng và U là tổng precision tại các vị trí đúng. Lấy trung bình hai thứ tự thay U và 1/H cho các truy vấn có H dương ở cả hai cách. Khi tính trên toàn nhóm, phần do U là +19,954, do 1/H là −13,671 và các lượt qua H bằng 0 là −0,026. Với mẫu số cố định 200, U/200 vẫn tăng 5,069 [1,764, 9,450] điểm. Kết quả không giải quyết thiên lệch chọn nhóm ở P790. Trên 840 truy vấn, AP giảm 0,246 và P@200 giảm 0,571. Không giữ cực đại. Chạy report791.py để tái lập.
