# Hiệu đính tính tái lập trước khi chấm FP

Hai lần mã hóa b17f8da6 và e90eba8b dừng trước khi xếp hạng vì kiểm tra vector Q vượt ngưỡng 1e−4 trên Ext-1. Tại e90eba8b, FP gốc và Q gốc sai khác tối đa 2,16e−6 và 1,50e−6, Q chẵn lẻ dưới ngưỡng. Cả 135 trường hợp vượt ngưỡng thuộc cột Q tráo. Lớn nhất là 0,0059938 ở truy vấn chỉ số 347.

[Đo lặp cd0f321f](patchstudy/fp_fill_check.py) 24 lần trên năm truy vấn có chênh lệch ở các lô đầu thấy sai lệch nhỏ của khoảng cách Euclid có thể chuyển pixel từ độ kín 0 sang 5,96e−8 hoặc 1,19e−7. Kiểm tra a>0 làm đổi tập phép tráo, nên dù giữ seed, mức tô lớn hơn có thể di chuyển đến vị trí khác. [Kết quả thô](patchstudy/fp_fill_check_numeric.json). Cả năm trường hợp có hai bản đồ cũ và đúng một bản đồ sau sửa.

Quy định mới cho cả hai hàng là dùng bình phương khoảng cách Euclid trên lưới nguyên trước khi tái dựng, làm tròn đến số nguyên gần nhất sau khi xác nhận sai số dưới 0,1. Căn bậc hai sau khi chia. Tái dựng theo min/max bảo toàn thứ tự dưới phép bình phương nên đây là cùng hình học trên số thực. Kiểm tra lại toàn bộ đặc trưng hai lần với kích thước lô khác nhau trước khi chấm. Giữ ngưỡng vector 1e−4 giữa hai lần mã hóa đã chuẩn hóa số học. Báo riêng chênh so mã cũ và đo lại mAP cột tráo của P376 thay vì coi đó là tái lập từng pixel. Không thay đổi cách chấm, nhãn hay seed.
