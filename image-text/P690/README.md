# P690 · Hai bản vẽ có cần dựa vào cùng một từ?

**Chỉ chẩn đoán trên 83 lớp tham chiếu D**. Dùng hai bản vẽ thật, không hợp lệ làm phương pháp một truy vấn. Không chấm hai split phát triển. Với q và r là phân bố DD của hai sketch, p là phân bố photo, so √[(q·p)(r·p)] với √(qr)·p. Tỷ số sau chia trước là hệ số Bhattacharyya giữa hai phân bố hậu nghiệm từ trên cùng photo. Kiểm tra trực tiếp trên lát cắt 8×9 mỗi nửa, sai số dưới 1,5e−14. Điểm số xếp trực tiếp ở float64. Độ lệch AP trung bình khi lặp lại DD so với P600 dưới 0,005 điểm, tối đa 1,60 điểm trên một sketch.

DD đạt 55,134. Khi được xem hai bản cùng nguồn, cho phép mỗi bản dùng từ riêng đạt 62,693. Buộc dùng chung từ đạt 62,033, chênh −0,661 [−0,948, −0,388]. Chênh này còn −0,644 khi chỉ tính ảnh khác nguồn trong hậu kiểm. Với đối chứng ghép bản thứ hai từ nguồn kế tiếp cùng lớp, dùng chung tập ảnh hậu kiểm cho cả hai cách ghép, tương tác chỉ +0,187 [−0,170, 0,554]. Không kết luận đây là lợi ích riêng của cùng nguồn. Mọi photo đều được chấm trước phân tích. Loại theo [kế hoạch](plan.md).

[Phân rã](results690.csv). Mã p690.py dùng cache abd630, report690.py cần P575/d600. Hai lượt đảo thứ tự của một cặp có cùng điểm khi dùng cả hai bản, bootstrap ghép cụm 83 lớp 10.000 lần seed 42.

## P691 · Phần tăng so với bản vẽ tốt hơn

Trên 1.328 nguồn tham chiếu, hai sketch thật với điểm trùng từ độc lập tăng 7,559 điểm so với trung bình hai lần truy hồi đơn. Trong 504 cặp chênh trên 20 điểm AP, mức tăng là 16,152 và đóng góp 6,130 trên tổng 7,559. Trên 486 cặp chênh không quá 5 điểm AP, mức tăng so với bản tốt hơn là +0,343 [0,057, 0,699]. Nếu cả hai AP dưới 20, mức tăng so với bản tốt hơn là −0,859 [−1,576, +0,011] trên 198 cặp. Không qua [tiêu chí](p691.md). Phân nhóm dựa trên kết quả và chọn bản tốt hơn đều dùng nhãn hậu kiểm. Tính theo kết quả của cả hai bản tạo phụ thuộc toán học giữa khoảng cách AP và mức tăng so với trung bình, không suy ra nhân quả. [Bảng](results691.csv).
