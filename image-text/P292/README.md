# P292 · Vì sao tăng số sketch khớp top 5 nhưng mAP vẫn giảm?

Đối chứng hậu nghiệm 27/12/2026. Photo DD từ P288 cố định, chỉ thay biểu diễn sketch từ P290, softmax β=90 rồi tích vô hướng. Chấm lại theo hàng trong evaluator, dùng để bác bỏ giả thuyết, không công nhận là một lần chạy phương pháp độc lập từng sketch từ đầu tới cuối. Đã đối chiếu cùng thứ tự truy vấn và nhãn. Mức sai khác AP tuyệt đối trung bình DD so với P288 dưới 0,0003 điểm. Dù có 96 và 109 khác biệt hạng tên chính xác giữa các cách nhân ma trận, không có mẫu đổi nhóm ở hai ngưỡng 5 và 512.

|Phép đọc|Ext‑1 mAP@all|Ext‑2 mAP@200|
|---|---:|---:|
|DD|76,251|74,527|
|P288 đưa tên đúng vào top 5 nhờ nhãn, riêng sketch|88,442|91,040|
|CLS gốc ở sketch qua cùng từ điển|74,368|74,978|
|P292 đọc trước MLP cuối ở sketch|76,148|73,811|

Độ lệch P292 so với DD bằng −0,103 [−1,497, +1,173] và −0,716 [−2,999, +1,233] điểm mAP theo bootstrap lớp 10.000 lượt. Cả hai khoảng đều chứa 0. Loại vì không đủ mức tăng, không kết luận có tác hại chắc chắn.

|Nhóm theo thay đổi thứ hạng đúng|Số Ext‑1|Đóng góp Δ|Số Ext‑2|Đóng góp Δ|
|---|---:|---:|---:|---:|
|Vào top 5|1.809|+0,309|1.434|+0,110|
|Rời top 5|180|−0,161|100|−0,056|
|Còn lại|12.190|−0,250|11.160|−0,769|

Phần thay đổi mAP của nhóm G là tổng chênh lệch AP trong G chia tổng truy vấn. AP gốc của nhóm mới vào là 89,33 và 93,49. Trung vị hạng cũ là 9 và 10. Nhóm này chỉ chiếm 3,24% và 1,44% mức tăng oracle. Ở nhóm đúng ngoài 512, số vào top 5 đều bằng 0. Riêng nhóm này đóng góp +7,91 và +11,64 điểm ở P288. Kết quả không hàm ý mọi sketch đều có thể tự xác định được tên đúng, hoặc tên đó là cách gọi duy nhất. P288 cũng thay vị trí từ bị hoán đổi. Không được dùng nhãn khi triển khai.

Đối chiếu `paired.csv`, `readouts.csv`. Chạy `send.py` với hai cache P288 và P290, xong dùng `report.py` rồi `paired.py`. Không dùng TU. Mọi phân tích bước sau giữ nguyên photo DD.

Đối chứng hậu nghiệm `matched.py` tính kỳ vọng đúng số lượng theo từng lớp. Trong số sketch tên đúng ngoài top 5, chọn ngẫu nhiên bằng số mới vào top 5 của P292 trong từng lớp rồi dùng P288. Mức tăng kỳ vọng +2,568/+2,188, so với +0,395/+0,237 nếu chọn các ca vừa được P292 đưa vào top 5. Chênh lệch ghép cặp theo lớp −2,17 [−2,88, −1,49] và −1,95 [−2,70, −1,26]. Dù số ca bằng nhau, P292 phần lớn làm đúng những ca vốn đã có AP cao.
