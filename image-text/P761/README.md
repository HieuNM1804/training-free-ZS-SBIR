# P761 · Phân rã thiệt hại AP theo thay đổi từng đầu vào

[Khóa trước](plan.md) · [Bảng](results.csv) · [Đối chứng chung](p762.md). Tính lại bằng `report.py`. Sửa thứ tự hai trục cuối trong script báo cáo. Tất cả 332 hàng phương pháp và lớp cộng đúng, liệt kê thô khớp và AP khớp KD trên 2.656 sketch mỗi cách. Giữ cả nguồn trong gallery. Bootstrap theo lớp 10.000 seed 42.

|83 lớp tham chiếu|AP|Đổi bản vẽ|Đổi thêm nguồn|Đổi ảnh đúng|Đổi ảnh sai|Vẫn sai|Nguồn và đồng điểm|
|---|---:|---:|---:|---:|---:|---:|---:|
|CLS|23,22|11,69|1,87|10,13|23,41|25,14|4,55|
|FP message|49,14|16,43|2,42|6,22|12,74|10,13|2,92|
|DD|55,13|17,32|2,14|5,34|8,60|8,68|2,77|
|P376|54,96|16,64|2,28|5,61|8,77|8,94|2,80|

Đơn vị điểm AP. Cột đổi bản vẽ trừ hai cột đổi photo đạt +3,37 [1,91, 4,83] ở DD và +2,27 [0,78, 3,76] ở P376. Đại lượng đo độ nhạy trên lỗi cũ, không xét số lỗi mới tạo ra. Không diễn giải thành số điểm tăng hay kết luận CLIP mất nét ở layer nào.
## P762 và P763 · Cùng cặp sai, cùng độ khó

[Thiết kế P762](p762.md) · [Bảng P762](results762.csv) · [Thiết kế P763](p763.md) · [Bảng P763](results763.csv). Trong 1.821.870 đảo chung có tổng trọng số 17,117 điểm, so sánh D trừ tổng hai thành phần thay photo. D là phần mất nhạy với việc thay bản vẽ cùng nguồn. Giữ nguyên cách đọc ảnh rồi chuyển từ cosine sang dot trên phân bố từ làm chênh lệch này tăng 2,248 [1,830, 2,667] đối với DD và 2,385 [1,932, 2,846] với P376. Đây là chuyển dịch tương đối, không phải mAP tăng. Phần vẫn còn sai khi thay tất cả giảm tương ứng 1,38 và 1,62 điểm.

| Thành phần làm dịch chuyển D trừ ảnh đúng và sai | DD | P376 |
|---|---:|---:|
| Thay cosine bằng tích logit đã trừ tâm | +1,323 | +1,544 |
| Phi tuyến phía sketch | +0,956 | +0,985 |
| Phi tuyến phía ảnh | −0,028 | −0,142 |
| Làm tròn | −0,003 | −0,002 |

Khi đánh giá cấu hình trung gian, giữ cặp và trọng số của P762. Cặp có thể chuyển thành đúng, nên tổng khối sai còn lại khác nhau giữa các cấu hình. Lấy trung bình hai thứ tự thay softmax. Các phần cộng đúng chênh lệch hai đầu. Sai số tái lập P761 và P762 bằng 0. P763 không cho thấy softmax sketch là phần lớn nhất. Dùng P764 để thử can thiệp đơn vào hình học của phép chiếu. Chưa biết Phương pháp nào khắc phục được mà không mất phân biệt.
