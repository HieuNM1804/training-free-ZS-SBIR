# P230 · Tác động của dãy logit khi đổi trình tự can thiệp

Cùng 14.179 sketch và 17.100 photo trên Ext-1, giữ bản trùng. Hậu kiểm [P204](../P204/README.md) và [P205](../P205/README.md), đối chiếu 11 cấu hình chung theo ID. FP 49 patch hai phía, photo tắt β và lấy căn xác suất. R lấy căn xác suất phía sketch, U chuẩn hóa L2 xác suất. Xét hai cách chuyển từ giữ β sketch sang tắt β. Thay dãy logit đã sắp trước khi thay thứ tự token, hoặc sau đó. Từng bước thay dãy giữ nguyên thứ tự. Đây là hai đường phân tích cùng một can thiệp.

| Thay dãy ở sketch | ΔmAP [CI95] | ΔmAP@200 | ΔAP từ ảnh sau hạng 1.000 CLIP | Hạng ảnh nguồn trong lớp cải thiện |
|---|---:|---:|---:|---:|
| R trước | +3,490 [2,378 đến 4,761] | +2,608 | +2,838 | 1,69 |
| R sau | +3,955 [2,544 đến 5,611] | +2,710 | +3,281 | 4,97 |
| U trước | −1,583 [−2,027 đến −1,206] | −1,523 | −1,140 | −0,21 |
| U sau | −1,382 [−1,790 đến −0,979] | −1,295 | −0,954 | −0,07 |

H1 trượt. Với R, 9.730 sketch tăng AP theo cả hai đường, 1.980 giảm và 2.469 đổi dấu. Trung bình mức thấp hơn từng sketch vẫn +2,198 [1,266 đến 3,249], tăng ở 21 lớp. Nhưng khi trừ mức cao hơn của thay thứ tự, chênh còn −0,555 [−2,143 đến 0,987], chỉ 11 lớp dương. Chưa đủ để khẳng định dãy quan trọng hơn thứ tự. Ước lượng tương tác R +0,465 [−0,009 đến 1,016].

H2 đạt. Lấy chênh lệch giữa phần tăng AP của nhóm ảnh đúng sau hạng 1.000 CLIP và phần còn lại. Khi chọn chênh lệch nhỏ hơn cho từng sketch, trung bình vẫn +1,441 [0,784 đến 2,226], 20 lớp dương. Ảnh được chia nhóm theo hạng CLIP gốc trước mọi can thiệp. Không suy ra độ khó riêng của từng ảnh hoặc khả năng phân biệt trong lớp.

H3 đạt. So mức thay đổi nhỏ hơn của R với mức lớn hơn của U trên từng sketch, chênh trung bình +2,214 [1,415 đến 3,080] và 22 lớp dương. Với mAP@200, chênh là −0,069 [−0,870 đến 0,835]. Hiệu ứng phụ thuộc độ tập trung khi chuyển logit thành vector. Chưa thể quy nguyên nhân cho riêng β hoặc dùng kết quả để chọn cách đọc từng sketch.

[Khóa trước phân tích](plan.md) và [thống kê](decision.json). Chạy `python check.py` từ thư mục chứa `ket-qua`. Khoảng tin cậy 95% bootstrap 25 cụm lớp ghép cặp, 10.000 lượt seed 42. Hậu kiểm sau khi biết điểm trung bình, chưa thử trên Route photo hay tập độc lập. Các phép lấy min và max dùng để đánh giá độ bền, không dùng khi truy hồi.
