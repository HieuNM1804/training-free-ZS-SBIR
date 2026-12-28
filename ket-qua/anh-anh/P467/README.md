# P467 · Cùng một từ làm đối chứng cho chính nó

**Loại.** Cả hai tập đã đo trên Kaggle offline. Trong nhóm DD sau hạng 512, mỗi tên lớp được so với 32 từ sát hạng DD. Ghép chính tên này với sketch lớp khác cũng xếp nó gần hạng đó. Cột thắng tính theo phần trăm cặp từ, không phải mAP. CI 95% ghép lớp đích 10.000 lượt, chỉ có 23 / 18 lớp có đối chứng. Khi ghép cố định chưa phản ánh bất định do chọn lại các sketch khác lớp.

|Chỉ số|Ext-1|Ext-2|
|---|---:|---:|
|Ghép được|1.918 / 1.929|2.357 / 2.369|
|Object trừ word, tỷ lệ thắng|34,44|38,78|
|Cùng tên, ảnh khác lớp|35,48|39,08|
|Chênh và CI theo lớp|−1,04 [−4,93, 2,53]|−0,30 [−3,94, 5,14]|
|Tên đúng vào 32 sau lấy hiệu|0|0|
|Chỉ word, tỷ lệ thắng|79,05|83,01|
|Chỉ word trên đối chứng|80,21|82,87|

Điểm cao của câu chứa word lặp lại khi từ chỉ sai lớp. Không đủ bằng chứng cho cơ chế đọc chữ hay nhận dạng hình cụ thể. Phân tích chỉ có giá trị có điều kiện khi đã ghép theo hạng DD. Không thể suy rộng cho mọi prompt hoặc xem tương đương với không còn tín hiệu.

Khóa trước [plan.md](plan.md). Với cache P308, P350 và P351 trên Kaggle, đặt PYTHONPATH tới .review, chạy `python -B run.py launch`, `python -B run.py check`, `python -B matched.py`. Tệp analysis.py khóa trước dừng ở kiểm tra hạng bằng tuyệt đối với P376. Trên 13.105 / 11.064 truy vấn có tên, DD từ P308 lệch 54 / 74 hạng tên so với lần chạy P376, tối đa 1 / 2 bậc. File matched.py thay kiểm tra này bằng khớp tuyệt đối cả hai cột hạng của mọi tên trên P458 với cùng P308, đồng thời kiểm tra nhóm 32, 512 khớp hoàn toàn với P376. Giữ nguyên phương pháp và mọi ngưỡng. [Kết quả](test.csv).
