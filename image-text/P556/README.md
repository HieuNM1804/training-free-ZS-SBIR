# P556 · Phân biệt biết danh sách lớp với biết đáp án

Hậu kiểm trên 14.179 và 12.694 sketch. Dùng DD với photo và dot cố định. Không có điểm triển khai mới. [Mã](report.py) và [kết quả có CI 95%](diagnostics.csv). Chạy `python report.py` với kết quả lưu P288, P289, P298, P376. Bootstrap ghép cặp theo lớp 10.000 lần, seed 42.

| Hậu kiểm | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| DD | 76,25 | 74,53 |
| Chọn tên có xác suất DD cao nhất trong danh sách lớp có mặt trong từ điển và nâng lên hạng 32 nếu thấp hơn | 77,48 | 75,48 |
| Cùng thao tác với tên thật của từng truy vấn | 81,93 | 82,63 |
| Chênh giữa hai can thiệp | +4,45 [2,95, 6,29] | +7,15 [4,09, 10,65] |

Các phép nâng tên dùng [P298](../P298/README.md). Khoảng cách giữa hai can thiệp đo giá trị chọn đúng từ trong thao tác cụ thể này. Chưa thể xác định nguyên nhân riêng của image encoder hay text encoder từ đây.

Với [P376](../P376/README.md), cộng 100 trừ AP trên các truy vấn có tên thật sau hạng 512, chia cho tổng 100 trừ AP trên toàn tập. Nhóm 1.929 / 2.369 truy vấn chiếm 47,52% / 53,88% phần thiếu. Lớp vắng tên được giữ trong mẫu số. Tỷ trọng này không dự đoán mức cải thiện có thể đạt.

[P318](../P318/README.md) giới hạn ứng viên ở top 512 và cho phép biết đáp án, chỉ nâng khi AP tăng. Mốc 77,53 / 76,13 chỉ áp dụng cho phép nâng một từ lên hạng 32. [P301](../P301/README.md) chọn theo AP một từ bất kỳ trong 32 từ đầu và thay toàn bộ vector, đạt 86,28 / 90,37 khi có nhãn. Hai bài kiểm tra trả lời hai câu hỏi khác nhau.
