# P464ap · Chia lại xác suất của hai tên có đủ để đạt 80 mAP?

**Không đủ trên đường can thiệp đã xét.** Dùng nhãn để biết tên đúng và chọn điểm tốt nhất trên cả đoạn cho mỗi sketch. Giữ tổng của hai xác suất, giữ nguyên mọi tọa độ khác, mọi photo và cách xếp hạng theo dot. Đối thủ cố định là lớp của photo sai có điểm DD cao nhất. Nếu thiếu một tên, giữ DD. Các điểm dưới đây chỉ là hậu kiểm.

|Tập được phép sửa|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Cận trên khi chỉ sửa top 1 sai, đủ tên|78,07894|76,70639|
|Cận trên khi sửa mọi sketch đủ tên|78,63551|77,16004|
|Chọn tốt nhất giữa DD và hai đầu mút cho mọi sketch đủ tên|78,62897|77,02518|
|Số sketch có đủ tên|12.143 / 14.179|9.778 / 12.694|

**Nhóm chính P464** gồm 1.370 / 1.574 sketch có top 1 sai, tên đúng vượt tên đối thủ và nằm ngoài 32. Chỉ thay đổi trên nhóm này, lợi ích trên toàn tập bị chặn ở +0,176 / +0,204 điểm. Nếu biết tên đúng và cho phép thêm max(q) vào tên ấy khi có lợi, điểm giả định là 81,138 / 81,030. Hai điều kiện dùng cùng tập truy vấn. Hiệu ứng này cần được kiểm chứng bằng cách tìm đúng từ và số lượng cần bổ sung khi không có đáp án.

## Kiểm tra

Tính bằng dot FP64 trực tiếp trên xác suất FP32. So với DD của P376 dùng điểm KD FP32, sai số AP trung bình tuyệt đối trên các sketch đủ tên là 0,00063 / 0,00269 điểm, lớn nhất 0,02052 / 0,62860. Không tuyên bố cận chính xác cho mọi cách làm tròn. Khoảng bootstrap trong CSV ước lượng độ biến thiên theo lớp, không phải chứng minh cận. Cận giải tích dùng thứ tự đếm số photo sai trên 16 đoạn như [kế hoạch](plan.md). Không có vi phạm ở nghiệm gốc và hai đỉnh trên 21.921 sketch. 59.312 phép so sánh độc lập trên đường điểm tổng hợp có sai số tối đa 2,23 × 10⁻¹⁶.

Tái lập sau P308, P462 trên Kaggle bằng launch.py và fetch.py. Từ gốc workspace chạy report.py và verify.py trong thư mục này. [Bảng](scores.csv) · [Mã khóa](locked.json) · [Top 1](../P464/README.md).
