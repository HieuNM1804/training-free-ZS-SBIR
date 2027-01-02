# Một từ có thể thắng nhờ nhóm ảnh nào?

[Nhóm ảnh tự gọi tên](SELF_NAMING_RESULTS.md) tối đa hóa xác suất của từng từ trước khi cho đối thủ cạnh tranh. Nhóm tốt nhất để phân biệt từ có thể khác. Kiểm tra trực tiếp bằng trò chơi tổng bằng không trên bảng xác suất p của CLIP photo. Không có sketch, nhãn hay lân cận ảnh khi giải.

## Bài toán

Với k=200 đặt D gồm các trọng số a không âm trên n ảnh, tổng 1 và từng phần tử không quá 1/k. Xét

$$d_w=\max_{a\in D}\min_{v\ne w}a^\top(p_w-p_v).$$

Giá trị d dương khi và chỉ khi có cách gộp ít nhất k ảnh có trọng số khác 0 trong D làm w thắng nghiêm ngặt. Nhóm có thể có hơn k ảnh. Đổi thứ tự hai phía sau khi cho đối thủ trộn từ theo phân bố b. Định lý minimax cho

$$d_w=\min_{b\in\Delta_{-w}}\mathrm{mean\,top}_k(p_w-Pb).$$

Vì tối ưu tuyến tính trên D đạt ở một nhóm k ảnh đều trọng số, mỗi b cụ thể cho một cận trên và mỗi a cụ thể cho một cận dưới. Trung bình k giá trị lớn nhất của p_w cũng là cận trên vì p không âm. Dùng nó loại từ không có khả năng vượt từ thứ 64. Với từ còn lại, mở dần tập đối thủ đến khi kiểm tra xong cận trên và dưới trên toàn từ điển. Nếu hai cận chưa tách được ranh giới chọn từ, báo sai số và không nhận chứng nhận thứ hạng. Tham chiếu [hình học bao lồi rút gọn](https://jinbo-bi.uconn.edu/wp-content/uploads/sites/2638/2018/12/GeometricSVM-bb-neurocomp.pdf). Tối ưu tuyến tính, giới hạn trọng số và minimax là các công cụ đã có.

## Đánh giá trước khi xem kết quả

Chọn 64 từ theo d. Sau đó bỏ toàn bộ nghiệm, dùng cùng bộ đọc Q, G độc lập và phép chấm trên danh sách như [trước](LEXICAL_TRANSFER_PROTOCOL.md). Đối chứng cùng số từ theo trung bình k lớn nhất, biên khi giữ nguyên k ảnh mạnh nhất, trung bình photo gốc, tần suất QG. Mốc P376, QG và FP. Đo cả toàn gallery và hai nửa chéo như trước. Kiểm tra số từ thay đổi, chênh với biên nhóm cũ, độ phủ từ quan trọng, chênh lệch ghép theo lớp. Chỉ cân nhắc phát triển nếu tối ưu nhóm thực sự thay đổi danh sách và có lợi so với biên nhóm cũ và tần suất QG trên cả hai split. Không dùng TU-Berlin. Đây là phép chọn tập từ có thể tính trước một lần, chưa khẳng định ưu thế về thời gian.
