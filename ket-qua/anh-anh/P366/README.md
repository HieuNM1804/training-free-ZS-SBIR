# P366 · Tách đóng góp của hai từ cực trị khỏi các từ thay đổi cùng chiều

Phép nhân ngược ở P365 là một đối chứng đã loại. Trên 1.000 / 840 sketch, KD từng sketch tại hai đầu mút và hai độ sâu khớp P365 chính xác. Tổng bốn số hạng Shapley khớp thay đổi AP đến sai số 1e−10. Đánh giá bằng 24 hoán vị trên 16 tổ hợp. CI 95% lấy lại cụm lớp ghép cặp 10.000 lần, seed 42.

|Thành phần|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Từ tăng nhiều nhất|+0,131|−1,345|
|Các từ tăng còn lại|+0,663|−0,808|
|Từ giảm nhiều nhất|+0,030|−0,222|
|Các từ giảm còn lại|+0,144|−0,371|
|Tổng|+0,967 [−0,588, 2,707]|−2,746 [−7,971, 0,882]|

Ở songbird, hai từ cực trị chỉ giải thích −5,03 và −6,19 trong −45,97 AP. Các từ tăng còn lại giải thích −27,86 AP (−31,27 và −24,45 trên hai nửa). Bác bỏ giả thuyết một từ cực trị gây ít nhất nửa thiệt hại của lớp này. Trên toàn mẫu Ext-2, từ tăng mạnh nhất gây −1,345 [−2,109, −0,679], chỉ có lợi ròng ở 2/21 lớp. Trên Ext-1 đổi độ sâu sang 200 cũng đảo dấu tổng. Không gán chênh lệch này hoàn toàn cho chuyển miền.

Đây là mô tả hậu kiểm của một can thiệp thất bại. Ở góc trung gian vector không nhất thiết có tổng 1. Các nhóm được lập theo độ thay đổi xác suất, chưa xác định được loại quan hệ ngữ nghĩa. Chạy launch.py, fetch.py, report.py với cùng cache như P365. Bảng terms.csv có thêm đối chứng dot thô, classes.csv dùng 0 cho cả lớp, 1 và 2 cho hai nửa. Không dùng nhãn để tính các nhóm từ.
